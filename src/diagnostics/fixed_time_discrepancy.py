"""Fixed-time weak-convergence discrepancy proxies over modal test-function banks."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from src.dynamics.particle_system import ParticleSystemSimulationResult
from src.observables.law_summary import (
    AveragedMarginalLawSurrogate,
    AveragedPathLawSurrogate,
    FixedTimeMarginalEnsemble,
    LabelIndexedPathEnsemble,
    average_marginal_ensemble_over_labels,
    extract_time_marginal,
)
from src.observables.test_functions import (
    FixedTimeTestFunction,
    evaluate_fixed_time_test_bank,
)


@dataclass(frozen=True)
class FixedTimeDiscrepancyReport:
    """Empirical discrepancy summary for fixed-time test-function banks."""

    time: float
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
            "time": self.time,
            "max_discrepancy": self.max_discrepancy,
            "mean_abs_discrepancy": self.mean_abs_discrepancy,
            "median_abs_discrepancy": self.median_abs_discrepancy,
            "std_abs_discrepancy": self.std_abs_discrepancy,
            "num_tests": float(len(self.test_names)),
            "num_particle_samples": float(self.num_particle_samples),
            "num_limit_samples": float(self.num_limit_samples),
        }


def estimate_fixed_time_discrepancy(
    *,
    particle_empirical_law: (
        ParticleSystemSimulationResult
        | LabelIndexedPathEnsemble
        | FixedTimeMarginalEnsemble
        | AveragedMarginalLawSurrogate
        | np.ndarray
    ),
    averaged_limit_law: (
        AveragedPathLawSurrogate
        | LabelIndexedPathEnsemble
        | FixedTimeMarginalEnsemble
        | AveragedMarginalLawSurrogate
        | np.ndarray
    ),
    tests: Sequence[FixedTimeTestFunction],
    time: float | None = None,
    time_index: int | None = None,
    particle_time_grid: np.ndarray | None = None,
    averaged_limit_time_grid: np.ndarray | None = None,
    atol: float = 1e-10,
) -> FixedTimeDiscrepancyReport:
    """Estimate fixed-time weak convergence proxy from test-function expectations.

    Args:
        particle_empirical_law: Finite-particle empirical law surrogate.
        averaged_limit_law: Averaged independent-process law surrogate.
        tests: Non-empty fixed-time test bank ``{varphi_j}``.
        time: Optional physical time for path-law inputs.
        time_index: Optional time index for path-law inputs.
        particle_time_grid: Required if particle input is raw path-array samples.
        averaged_limit_time_grid: Required if limit input is raw path-array samples.
        atol: Time-grid matching tolerance when selecting by ``time``.
    """
    if len(tests) == 0:
        raise ValueError("tests must be a non-empty collection.")

    particle_samples, particle_time = _coerce_fixed_time_samples(
        particle_empirical_law,
        role_name="particle_empirical_law",
        time=time,
        time_index=time_index,
        explicit_time_grid=particle_time_grid,
        atol=atol,
    )
    limit_samples, limit_time = _coerce_fixed_time_samples(
        averaged_limit_law,
        role_name="averaged_limit_law",
        time=time,
        time_index=time_index,
        explicit_time_grid=averaged_limit_time_grid,
        atol=atol,
    )
    if abs(particle_time - limit_time) > atol:
        raise ValueError("particle and limit fixed-time slices must agree within tolerance.")

    particle_eval = evaluate_fixed_time_test_bank(samples=particle_samples, tests=tests)
    limit_eval = evaluate_fixed_time_test_bank(samples=limit_samples, tests=tests)
    particle_expectations = particle_eval.mean(axis=1)
    limit_expectations = limit_eval.mean(axis=1)
    discrepancies = np.abs(particle_expectations - limit_expectations)

    return FixedTimeDiscrepancyReport(
        time=particle_time,
        test_names=tuple(test.name for test in tests),
        particle_expectations=particle_expectations,
        averaged_limit_expectations=limit_expectations,
        discrepancies=discrepancies,
        max_discrepancy=float(np.max(discrepancies)),
        mean_abs_discrepancy=float(np.mean(discrepancies)),
        median_abs_discrepancy=float(np.median(discrepancies)),
        std_abs_discrepancy=float(np.std(discrepancies)),
        num_particle_samples=int(particle_samples.shape[0]),
        num_limit_samples=int(limit_samples.shape[0]),
    )


def _coerce_fixed_time_samples(
    law_input: (
        ParticleSystemSimulationResult
        | AveragedPathLawSurrogate
        | LabelIndexedPathEnsemble
        | FixedTimeMarginalEnsemble
        | AveragedMarginalLawSurrogate
        | np.ndarray
    ),
    *,
    role_name: str,
    time: float | None,
    time_index: int | None,
    explicit_time_grid: np.ndarray | None,
    atol: float,
) -> tuple[np.ndarray, float]:
    """Coerce supported fixed-time law representations to pooled samples plus time."""
    if isinstance(law_input, FixedTimeMarginalEnsemble):
        averaged = average_marginal_ensemble_over_labels(law_input)
        return np.asarray(averaged.modal_samples, dtype=float), float(averaged.time)

    if isinstance(law_input, AveragedMarginalLawSurrogate):
        return np.asarray(law_input.modal_samples, dtype=float), float(law_input.time)

    if isinstance(law_input, LabelIndexedPathEnsemble):
        marginal = extract_time_marginal(law_input, time=time, time_index=time_index, atol=atol)
        averaged = average_marginal_ensemble_over_labels(marginal)
        return np.asarray(averaged.modal_samples, dtype=float), float(averaged.time)

    if isinstance(law_input, AveragedPathLawSurrogate):
        idx = _resolve_time_index(
            time_grid=np.asarray(law_input.time_grid, dtype=float),
            time=time,
            time_index=time_index,
            atol=atol,
        )
        return np.asarray(law_input.modal_paths[:, idx, :], dtype=float), float(law_input.time_grid[idx])

    if isinstance(law_input, ParticleSystemSimulationResult):
        idx = _resolve_time_index(
            time_grid=np.asarray(law_input.time_grid, dtype=float),
            time=time,
            time_index=time_index,
            atol=atol,
        )
        samples = np.asarray(law_input.modal_paths[idx, :, :], dtype=float)
        return samples, float(law_input.time_grid[idx])

    samples = np.asarray(law_input, dtype=float)
    if samples.ndim == 2:
        if time is None and time_index is None:
            raise ValueError(f"{role_name} fixed-time raw samples require time or time_index.")
        return samples, float(time if time is not None else time_index)
    if samples.ndim != 3:
        raise ValueError(f"{role_name} raw path samples must have shape (S, T, K).")
    if explicit_time_grid is None:
        raise ValueError(f"{role_name} raw path samples require an explicit time grid.")
    grid = np.asarray(explicit_time_grid, dtype=float)
    idx = _resolve_time_index(time_grid=grid, time=time, time_index=time_index, atol=atol)
    return samples[:, idx, :], float(grid[idx])


def _resolve_time_index(
    *,
    time_grid: np.ndarray,
    time: float | None,
    time_index: int | None,
    atol: float,
) -> int:
    """Resolve fixed-time request for one-dimensional time grids."""
    if time_grid.ndim != 1:
        raise ValueError("time_grid must be one-dimensional.")
    if (time is None) == (time_index is None):
        raise ValueError("Exactly one of time or time_index must be provided.")
    if time_index is not None:
        idx = int(time_index)
        if idx < 0 or idx >= time_grid.shape[0]:
            raise ValueError("time_index out of bounds for the provided time grid.")
        return idx
    delta = np.abs(time_grid - float(time))
    idx = int(np.argmin(delta))
    if delta[idx] > atol:
        raise ValueError(f"time={time} is not on the time grid within atol={atol}.")
    return idx


__all__ = [
    "FixedTimeDiscrepancyReport",
    "estimate_fixed_time_discrepancy",
]
