"""Unit tests for empirical law-summary and path-feature observables."""

from __future__ import annotations

import numpy as np
import pytest

from src.observables.law_summary import (
    LabelIndexedPathEnsemble,
    average_feature_embedding_over_labels,
    average_marginal_ensemble_over_labels,
    average_path_ensemble_over_labels,
    empirical_marginal_functional_mean_averaged,
    empirical_marginal_functional_mean_by_label,
    empirical_path_functional_mean_averaged,
    empirical_path_functional_mean_by_label,
    extract_time_marginal,
)
from src.observables.path_features import (
    concatenate_feature_embeddings,
    selected_modal_coordinates_at_times,
    sup_norms_of_selected_modes,
    time_integrals_of_modal_coordinates,
    time_integrated_energy,
)


def _build_reference_ensemble() -> LabelIndexedPathEnsemble:
    """Construct a small deterministic label-indexed ensemble for tests."""
    labels = np.array([0.25, 0.75], dtype=float)
    time_grid = np.array([0.0, 0.5, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [
                [[1.0, 0.0], [2.0, 0.5], [3.0, 1.0]],
                [[4.0, 0.0], [5.0, 0.5], [6.0, 1.0]],
            ],
            [
                [[2.0, 1.0], [3.0, 1.5], [4.0, 2.0]],
                [[5.0, 1.0], [6.0, 1.5], [7.0, 2.0]],
            ],
        ],
        dtype=float,
    )
    return LabelIndexedPathEnsemble(labels=labels, time_grid=time_grid, modal_paths=modal_paths)


def test_labelwise_vs_averaged_empirical_means_are_distinct() -> None:
    """Fixed-label empirical laws are distinct from label-averaged surrogates."""
    ensemble = _build_reference_ensemble()
    marginal = extract_time_marginal(ensemble, time=1.0)

    by_label = empirical_marginal_functional_mean_by_label(marginal, lambda x: x[0])
    averaged = empirical_marginal_functional_mean_averaged(marginal, lambda x: x[0])

    assert np.allclose(by_label, np.array([3.5, 6.5], dtype=float))
    assert np.isclose(averaged, 5.0)
    assert by_label[0] != by_label[1]


def test_path_feature_maps_produce_expected_shapes_and_values() -> None:
    """Feature maps produce deterministic values for a simple ensemble."""
    ensemble = _build_reference_ensemble()

    point_features = selected_modal_coordinates_at_times(
        ensemble,
        mode_indices=[0, 1],
        sample_times=[0.0, 1.0],
    )
    integral_features = time_integrals_of_modal_coordinates(ensemble, mode_indices=[0])
    energy_features = time_integrated_energy(ensemble)
    sup_features = sup_norms_of_selected_modes(ensemble, mode_indices=[1])
    combined = concatenate_feature_embeddings([point_features, integral_features, energy_features])

    assert point_features.feature_values.shape == (2, 2, 4)
    assert point_features.feature_names == (
        "x_mode_0_t_0",
        "x_mode_1_t_0",
        "x_mode_0_t_1",
        "x_mode_1_t_1",
    )
    assert np.allclose(point_features.feature_values[0, 0], np.array([1.0, 0.0, 3.0, 1.0], dtype=float))
    assert np.isclose(integral_features.feature_values[0, 0, 0], 2.0)
    assert np.isclose(energy_features.feature_values[0, 0, 0], 4.875)
    assert np.isclose(sup_features.feature_values[1, 1, 0], 2.0)
    assert combined.feature_values.shape == (2, 2, 6)


def test_label_aggregation_helpers_pool_replica_label_samples() -> None:
    """Aggregation over labels pools samples while preserving feature semantics."""
    ensemble = _build_reference_ensemble()
    marginal = extract_time_marginal(ensemble, time_index=2)
    energy_features = time_integrated_energy(ensemble, mode_indices=[0])

    averaged_paths = average_path_ensemble_over_labels(ensemble)
    averaged_marginal = average_marginal_ensemble_over_labels(marginal)
    averaged_features = average_feature_embedding_over_labels(energy_features)

    assert averaged_paths.modal_paths.shape == (4, 3, 2)
    assert averaged_marginal.modal_samples.shape == (4, 2)
    assert averaged_features.feature_values.shape == (4, 1)
    assert averaged_paths.source_num_labels == 2
    assert np.isclose(averaged_marginal.time, 1.0)


def test_single_label_edge_case_matches_labelwise_and_averaged_means() -> None:
    """With one label, fixed-label and averaged means coincide."""
    labels = np.array([0.4], dtype=float)
    time_grid = np.array([0.0, 1.0], dtype=float)
    modal_paths = np.array(
        [
            [[[1.0], [3.0]]],
            [[[2.0], [4.0]]],
        ],
        dtype=float,
    )
    ensemble = LabelIndexedPathEnsemble(labels=labels, time_grid=time_grid, modal_paths=modal_paths)

    by_label = empirical_path_functional_mean_by_label(
        ensemble,
        lambda path, t: float(np.trapezoid(path[:, 0], x=t)),
    )
    averaged = empirical_path_functional_mean_averaged(
        ensemble,
        lambda path, t: float(np.trapezoid(path[:, 0], x=t)),
    )

    assert by_label.shape == (1,)
    assert np.isclose(by_label[0], averaged)


def test_law_summary_and_features_raise_on_invalid_contracts() -> None:
    """Invalid shape/index/time requests trigger explicit contract failures."""
    with pytest.raises(ValueError, match="modal_paths label axis"):
        LabelIndexedPathEnsemble(
            labels=np.array([0.1], dtype=float),
            time_grid=np.array([0.0, 1.0], dtype=float),
            modal_paths=np.zeros((2, 2, 2, 1), dtype=float),
        )

    ensemble = _build_reference_ensemble()
    with pytest.raises(ValueError, match="not on the time grid"):
        extract_time_marginal(ensemble, time=0.125, atol=1e-12)

    with pytest.raises(ValueError, match="out of bounds"):
        selected_modal_coordinates_at_times(
            ensemble,
            mode_indices=[0, 99],
            sample_times=[0.0],
        )
