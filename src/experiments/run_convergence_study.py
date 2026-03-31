"""Outer-loop convergence-in-probability study over particle sizes."""

from __future__ import annotations

from dataclasses import dataclass

from src.config.schemas import ExperimentConfig
from src.diagnostics.probability_estimates import (
    ProbabilityEstimate,
    estimate_probability_exceedance,
)
from src.experiments.run_trial import TrialResult, run_trial


@dataclass(frozen=True)
class FixedTimeProbabilityCurve:
    """Probability curve ``P(error_t > epsilon)`` at one fixed time."""

    time: float
    estimates: list[ProbabilityEstimate]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "time": self.time,
            "estimates": [estimate.as_dict() for estimate in self.estimates],
        }


@dataclass(frozen=True)
class NConvergenceResult:
    """Study output for one particle count ``N``."""

    n_particles: int
    trial_results: list[TrialResult]
    pathspace_samples: list[float]
    fixed_time_samples: dict[float, list[float]]
    pathspace_probability_curve: list[ProbabilityEstimate]
    fixed_time_probability_curves: list[FixedTimeProbabilityCurve]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "n_particles": self.n_particles,
            "trial_results": [trial.as_dict() for trial in self.trial_results],
            "pathspace_samples": self.pathspace_samples,
            "fixed_time_samples": {
                str(time): samples for time, samples in self.fixed_time_samples.items()
            },
            "pathspace_probability_curve": [
                estimate.as_dict() for estimate in self.pathspace_probability_curve
            ],
            "fixed_time_probability_curves": [
                curve.as_dict() for curve in self.fixed_time_probability_curves
            ],
        }


@dataclass(frozen=True)
class ConvergenceStudyResult:
    """Aggregate convergence-in-probability study result across ``N``."""

    n_values: list[int]
    outer_trials: int
    epsilons: list[float]
    by_n: list[NConvergenceResult]

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "n_values": self.n_values,
            "outer_trials": self.outer_trials,
            "epsilons": self.epsilons,
            "by_n": [entry.as_dict() for entry in self.by_n],
        }


def run_convergence_study(
    *,
    cfg: ExperimentConfig,
    epsilons: list[float],
    n_list: list[int] | None = None,
    num_trials: int | None = None,
    base_seed: int | None = None,
) -> ConvergenceStudyResult:
    """Estimate convergence-in-probability curves over ``N`` and ``epsilon``.

    Args:
        cfg: Typed experiment configuration.
        epsilons: Threshold values for exceedance probabilities.
        n_list: Optional override for particle sizes. Defaults to ``cfg.particle_system.N_list``.
        num_trials: Optional override for outer trial count. Defaults to
            ``cfg.particle_system.number_of_outer_trials_S``.
        base_seed: Optional deterministic seed anchor.

    Returns:
        ConvergenceStudyResult: Structured serializable results for plotting/statistics.
    """
    resolved_n_list = list(cfg.particle_system.N_list if n_list is None else n_list)
    if len(resolved_n_list) == 0:
        raise ValueError("n_list must be non-empty.")
    if any(value <= 0 for value in resolved_n_list):
        raise ValueError("n_list entries must be positive.")
    resolved_trials = (
        cfg.particle_system.number_of_outer_trials_S if num_trials is None else int(num_trials)
    )
    if resolved_trials <= 0:
        raise ValueError("num_trials must be positive.")

    resolved_epsilons = sorted(set(float(value) for value in epsilons))
    if len(resolved_epsilons) == 0:
        raise ValueError("epsilons must be non-empty.")
    if any(value < 0.0 for value in resolved_epsilons):
        raise ValueError("epsilons must be non-negative.")

    by_n: list[NConvergenceResult] = []
    fixed_times = [float(value) for value in cfg.diagnostics.fixed_diagnostic_times]
    for n_particles in resolved_n_list:
        trial_results: list[TrialResult] = []
        pathspace_samples: list[float] = []
        fixed_time_samples: dict[float, list[float]] = {time: [] for time in fixed_times}

        for trial_index in range(resolved_trials):
            trial = run_trial(
                cfg=cfg,
                n_particles=n_particles,
                trial_index=trial_index,
                base_seed=base_seed,
            )
            trial_results.append(trial)
            pathspace_samples.append(trial.pathspace.max_discrepancy)
            for fixed_idx, fixed_entry in enumerate(trial.fixed_time):
                fixed_time_samples[fixed_times[fixed_idx]].append(fixed_entry.max_discrepancy)

        path_curve = estimate_probability_exceedance(
            samples=pathspace_samples,
            epsilons=resolved_epsilons,
        )
        fixed_curves = [
            FixedTimeProbabilityCurve(
                time=time,
                estimates=estimate_probability_exceedance(
                    samples=fixed_time_samples[time],
                    epsilons=resolved_epsilons,
                ),
            )
            for time in fixed_times
        ]
        by_n.append(
            NConvergenceResult(
                n_particles=n_particles,
                trial_results=trial_results,
                pathspace_samples=pathspace_samples,
                fixed_time_samples=fixed_time_samples,
                pathspace_probability_curve=path_curve,
                fixed_time_probability_curves=fixed_curves,
            )
        )

    return ConvergenceStudyResult(
        n_values=resolved_n_list,
        outer_trials=resolved_trials,
        epsilons=resolved_epsilons,
        by_n=by_n,
    )


__all__ = [
    "ConvergenceStudyResult",
    "FixedTimeProbabilityCurve",
    "NConvergenceResult",
    "run_convergence_study",
]
