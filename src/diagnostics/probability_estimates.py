"""Empirical convergence-in-probability estimators from discrepancy samples."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProbabilityEstimate:
    """Empirical estimate of ``P(error > epsilon)`` at one threshold.

    Args:
        epsilon: Threshold ``epsilon`` in ``P(error > epsilon)``.
        estimate: Empirical exceedance probability.
        exceedance_count: Number of samples strictly larger than ``epsilon``.
        sample_count: Total number of discrepancy samples.
    """

    epsilon: float
    estimate: float
    exceedance_count: int
    sample_count: int

    def as_dict(self) -> dict[str, float | int]:
        """Return a JSON-serializable dictionary view."""
        return {
            "epsilon": self.epsilon,
            "estimate": self.estimate,
            "exceedance_count": self.exceedance_count,
            "sample_count": self.sample_count,
        }


def estimate_probability_exceedance(
    *,
    samples: list[float],
    epsilons: list[float],
) -> list[ProbabilityEstimate]:
    """Estimate empirical exceedance probabilities for multiple thresholds.

    Args:
        samples: Discrepancy samples ``D_N^{(s)}``.
        epsilons: Thresholds for ``P(D_N > epsilon)``.

    Returns:
        list[ProbabilityEstimate]: Ordered by the sorted unique epsilon values.

    Raises:
        ValueError: If inputs are empty or contain invalid values.
    """
    if len(samples) == 0:
        raise ValueError("samples must be non-empty.")
    if len(epsilons) == 0:
        raise ValueError("epsilons must be non-empty.")
    if any(value < 0.0 for value in epsilons):
        raise ValueError("epsilons must be non-negative.")

    sample_count = len(samples)
    sorted_epsilons = sorted(set(float(value) for value in epsilons))
    estimates: list[ProbabilityEstimate] = []
    for epsilon in sorted_epsilons:
        exceedance_count = sum(1 for value in samples if value > epsilon)
        estimates.append(
            ProbabilityEstimate(
                epsilon=epsilon,
                estimate=float(exceedance_count / sample_count),
                exceedance_count=exceedance_count,
                sample_count=sample_count,
            )
        )
    return estimates


__all__ = ["ProbabilityEstimate", "estimate_probability_exceedance"]
