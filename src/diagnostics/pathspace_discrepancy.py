"""Path-space weak-convergence discrepancy proxies over theorem-facing test banks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.dynamics.particle_system import ParticleSystemSimulationResult
from src.observables.law_summary import (
    AveragedPathLawSurrogate,
    LabelIndexedPathEnsemble,
    average_path_ensemble_over_labels,
)
from src.observables.test_functions import (
    PathTestFunction,
    evaluate_path_test_bank,
)


@dataclass(frozen=True)
class PathspaceDiscrepancyReport:
    """Empirical discrepancy summary for path-space test-function banks.

    The two compared empirical laws are:
    - particle empirical law: pooled trajectories from the finite-``N`` particle system,
    - averaged-limit surrogate law: pooled trajectories from the averaged
      independent-process approximation.
    """

    test_names: tuple[str, ...]
    particle_expectations: np.ndarray
    averaged_limit_expectations: np.ndarray
    discrepancies: np.ndarray
    max_discrepancy: float
    mean_abs_discrepancy: float
    median_abs_discrepancy: float
    std_abs_discrepancy: float
    num_particle_samples: int
    num_limit_samples: int

    def as_summary_dict(self) -> dict[str, float]:
        """Return scalar summary metrics for lightweight reporting."""
        return {
            "max_discrepancy": self.max_discrepancy,
            "mean_abs_discrepancy": self.mean_abs_discrepancy,
            "median_abs_discrepancy": self.median_abs_discrepancy,
            "std_abs_discrepancy": self.std_abs_discrepancy,
            "num_tests": float(len(self.test_names)),
            "num_particle_samples": float(self.num_particle_samples),
            "num_limit_samples": float(self.num_limit_samples),
        }


def estimate_pathspace_discrepancy(
    *,
    particle_empirical_law: (
        ParticleSystemSimulationResult
        | AveragedPathLawSurrogate
        | LabelIndexedPathEnsemble
        | np.ndarray
    ),
    averaged_limit_law: AveragedPathLawSurrogate | LabelIndexedPathEnsemble | np.ndarray,
    tests: Sequence[PathTestFunction],
    particle_time_grid: np.ndarray | None = None,
    averaged_limit_time_grid: np.ndarray | None = None,
    atol: float = 1e-10,
) -> PathspaceDiscrepancyReport:
    """Estimate theorem-facing path-space weak convergence discrepancy proxy.

    Args:
        particle_empirical_law: Finite-particle empirical law surrogate.
            Supported inputs:
            - ``ParticleSystemSimulationResult`` with internal shape ``(T, N, K)``,
            - ``AveragedPathLawSurrogate`` or ``LabelIndexedPathEnsemble``,
            - raw pooled samples of shape ``(S, T, K)``.
        averaged_limit_law: Averaged independent-process law surrogate.
            Supported inputs:
            - ``AveragedPathLawSurrogate`` or ``LabelIndexedPathEnsemble``,
            - raw pooled samples of shape ``(S, T, K)``.
        tests: Non-empty path-space test bank ``{Phi_j}``.
        particle_time_grid: Required only if particle samples are passed as raw arrays.
        averaged_limit_time_grid: Required only if limit samples are passed as raw arrays.
        atol: Time-grid matching tolerance.

    Returns:
        PathspaceDiscrepancyReport: Per-test and summary discrepancy statistics.
    """
    if len(tests) == 0:
        raise ValueError("tests must be a non-empty collection.")

    particle_paths, particle_grid = _coerce_path_samples(
        particle_empirical_law,
        explicit_time_grid=particle_time_grid,
        role_name="particle_empirical_law",
    )
    limit_paths, limit_grid = _coerce_path_samples(
        averaged_limit_law,
        explicit_time_grid=averaged_limit_time_grid,
        role_name="averaged_limit_law",
    )
    _validate_matching_time_grids(particle_grid, limit_grid, atol=atol)

    particle_eval = evaluate_path_test_bank(paths=particle_paths, time_grid=particle_grid, tests=tests)
    limit_eval = evaluate_path_test_bank(paths=limit_paths, time_grid=limit_grid, tests=tests)

    particle_expectations = particle_eval.mean(axis=1)
    limit_expectations = limit_eval.mean(axis=1)
    discrepancies = np.abs(particle_expectations - limit_expectations)

    return PathspaceDiscrepancyReport(
        test_names=tuple(test.name for test in tests),
        particle_expectations=particle_expectations,
        averaged_limit_expectations=limit_expectations,
        discrepancies=discrepancies,
        max_discrepancy=float(np.max(discrepancies)),
        mean_abs_discrepancy=float(np.mean(discrepancies)),
        median_abs_discrepancy=float(np.median(discrepancies)),
        std_abs_discrepancy=float(np.std(discrepancies)),
        num_particle_samples=int(particle_paths.shape[0]),
        num_limit_samples=int(limit_paths.shape[0]),
    )


def _coerce_path_samples(
    law_input: ParticleSystemSimulationResult | AveragedPathLawSurrogate | LabelIndexedPathEnsemble | np.ndarray,
    *,
    explicit_time_grid: np.ndarray | None,
    role_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Coerce supported path-law representations to pooled samples plus grid."""
    if isinstance(law_input, ParticleSystemSimulationResult):
        pooled_paths = np.transpose(law_input.modal_paths, (1, 0, 2))
        return np.asarray(pooled_paths, dtype=float), np.asarray(law_input.time_grid, dtype=float)

    if isinstance(law_input, LabelIndexedPathEnsemble):
        averaged = average_path_ensemble_over_labels(law_input)
        return np.asarray(averaged.modal_paths, dtype=float), np.asarray(averaged.time_grid, dtype=float)

    if isinstance(law_input, AveragedPathLawSurrogate):
        return np.asarray(law_input.modal_paths, dtype=float), np.asarray(law_input.time_grid, dtype=float)

    paths = np.asarray(law_input, dtype=float)
    if paths.ndim != 3:
        raise ValueError(f"{role_name} raw samples must have shape (S, T, K).")
    if explicit_time_grid is None:
        raise ValueError(f"{role_name} raw samples require an explicit time grid.")
    grid = np.asarray(explicit_time_grid, dtype=float)
    if grid.ndim != 1 or grid.shape[0] != paths.shape[1]:
        raise ValueError(f"{role_name} time grid must be one-dimensional with length T.")
    return paths, grid


def _validate_matching_time_grids(
    particle_time_grid: np.ndarray,
    limit_time_grid: np.ndarray,
    *,
    atol: float,
) -> None:
    """Validate compatible time grids before path-space comparison."""
    if particle_time_grid.shape != limit_time_grid.shape:
        raise ValueError("particle and limit time grids must have identical shapes.")
    if not np.allclose(particle_time_grid, limit_time_grid, atol=atol, rtol=0.0):
        raise ValueError("particle and limit time grids must match within tolerance.")


__all__ = [
    "PathspaceDiscrepancyReport",
    "estimate_pathspace_discrepancy",
]
