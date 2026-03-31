"""Unit tests for theorem-facing discrepancy estimators."""

from __future__ import annotations

import numpy as np
import pytest

from src.diagnostics.fixed_time_discrepancy import estimate_fixed_time_discrepancy
from src.diagnostics.pathspace_discrepancy import estimate_pathspace_discrepancy
from src.dynamics.particle_system import ParticleSystemMetadata, ParticleSystemSimulationResult
from src.observables.law_summary import AveragedPathLawSurrogate, LabelIndexedPathEnsemble
from src.observables.test_functions import (
    FixedTimeTestFunction,
    PathTestFunction,
    modal_identity_feature_map,
    terminal_modal_feature_map,
)


def test_pathspace_discrepancy_matches_empirical_expectation_difference() -> None:
    """Path-space report tracks per-test expectation differences and max proxy."""
    particle_result = ParticleSystemSimulationResult(
        time_grid=np.array([0.0, 1.0], dtype=float),
        modal_paths=np.array(
            [
                [[0.0], [0.0]],
                [[1.0], [2.0]],
            ],
            dtype=float,
        ),
        field_paths=None,
        field_time_indices=None,
        metadata=ParticleSystemMetadata(
            num_particles=2,
            num_modes=1,
            num_steps=1,
            dt=1.0,
            seed=1,
            drift_scale=0.5,
            diffusion_scale=0.5,
        ),
    )
    averaged_limit = AveragedPathLawSurrogate(
        time_grid=np.array([0.0, 1.0], dtype=float),
        modal_paths=np.array(
            [
                [[0.0], [0.0]],
                [[0.0], [0.0]],
                [[0.0], [0.0]],
            ],
            dtype=float,
        ),
        source_num_labels=3,
    )
    tests = (
        PathTestFunction(
            name="phi_terminal_mode_0",
            feature_map=terminal_modal_feature_map([0]),
            weights=np.array([1.0], dtype=float),
        ),
    )

    report = estimate_pathspace_discrepancy(
        particle_empirical_law=particle_result,
        averaged_limit_law=averaged_limit,
        tests=tests,
    )

    expected_particle = 0.5 * (np.tanh(1.0) + np.tanh(2.0))
    assert report.test_names == ("phi_terminal_mode_0",)
    assert np.allclose(report.particle_expectations, np.array([expected_particle], dtype=float))
    assert np.allclose(report.averaged_limit_expectations, np.array([0.0], dtype=float))
    assert np.allclose(report.discrepancies, np.array([expected_particle], dtype=float))
    assert np.isclose(report.max_discrepancy, expected_particle)


def test_fixed_time_discrepancy_uses_label_averaged_particle_law() -> None:
    """Fixed-time proxy compares particle empirical law vs averaged-limit surrogate."""
    label_ensemble = LabelIndexedPathEnsemble(
        labels=np.array([0.25, 0.75], dtype=float),
        time_grid=np.array([0.0, 1.0], dtype=float),
        modal_paths=np.array(
            [
                [
                    [[0.0], [1.0]],
                    [[0.0], [3.0]],
                ]
            ],
            dtype=float,
        ),
    )
    averaged_limit = AveragedPathLawSurrogate(
        time_grid=np.array([0.0, 1.0], dtype=float),
        modal_paths=np.array(
            [
                [[0.0], [0.0]],
                [[0.0], [0.0]],
            ],
            dtype=float,
        ),
        source_num_labels=2,
    )
    tests = (
        FixedTimeTestFunction(
            name="varphi_mode_0",
            feature_map=modal_identity_feature_map([0]),
            weights=np.array([1.0], dtype=float),
        ),
    )

    report = estimate_fixed_time_discrepancy(
        particle_empirical_law=label_ensemble,
        averaged_limit_law=averaged_limit,
        tests=tests,
        time=1.0,
    )

    expected_particle = 0.5 * (np.tanh(1.0) + np.tanh(3.0))
    assert np.isclose(report.time, 1.0)
    assert np.allclose(report.particle_expectations, np.array([expected_particle], dtype=float))
    assert np.allclose(report.averaged_limit_expectations, np.array([0.0], dtype=float))
    assert np.isclose(report.max_discrepancy, expected_particle)
    assert report.num_particle_samples == 2
    assert report.num_limit_samples == 2


def test_fixed_time_edge_case_identical_samples_give_zero_discrepancy() -> None:
    """Identical fixed-time sample sets produce zero discrepancy."""
    samples = np.array([[1.0, -1.0], [0.5, -0.5]], dtype=float)
    tests = (
        FixedTimeTestFunction(
            name="varphi_avg_mode",
            feature_map=modal_identity_feature_map([0, 1]),
            weights=np.array([0.5, 0.5], dtype=float),
        ),
    )

    report = estimate_fixed_time_discrepancy(
        particle_empirical_law=samples,
        averaged_limit_law=samples.copy(),
        tests=tests,
        time=0.5,
    )

    assert np.allclose(report.discrepancies, np.array([0.0], dtype=float))
    assert np.isclose(report.max_discrepancy, 0.0)


def test_discrepancies_raise_on_invalid_time_contracts() -> None:
    """Invalid grid/time selections trigger explicit discrepancy-contract failures."""
    path_samples = np.zeros((2, 2, 1), dtype=float)
    tests_path = (
        PathTestFunction(
            name="phi_terminal",
            feature_map=terminal_modal_feature_map([0]),
            weights=np.array([1.0], dtype=float),
        ),
    )
    with pytest.raises(ValueError, match="time grids must match"):
        estimate_pathspace_discrepancy(
            particle_empirical_law=path_samples,
            averaged_limit_law=path_samples,
            tests=tests_path,
            particle_time_grid=np.array([0.0, 1.0], dtype=float),
            averaged_limit_time_grid=np.array([0.0, 0.5], dtype=float),
        )

    tests_fixed = (
        FixedTimeTestFunction(
            name="varphi_mode_0",
            feature_map=modal_identity_feature_map([0]),
            weights=np.array([1.0], dtype=float),
        ),
    )
    with pytest.raises(ValueError, match="Exactly one of time or time_index"):
        estimate_fixed_time_discrepancy(
            particle_empirical_law=np.zeros((2, 2, 1), dtype=float),
            averaged_limit_law=np.zeros((2, 2, 1), dtype=float),
            tests=tests_fixed,
            particle_time_grid=np.array([0.0, 1.0], dtype=float),
            averaged_limit_time_grid=np.array([0.0, 1.0], dtype=float),
        )
