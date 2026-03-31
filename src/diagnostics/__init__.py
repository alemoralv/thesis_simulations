"""Discrepancy diagnostics for weak-convergence proxy evaluation."""

from src.diagnostics.fixed_time_discrepancy import (
    FixedTimeDiscrepancyReport,
    estimate_fixed_time_discrepancy,
)
from src.diagnostics.pathspace_discrepancy import (
    PathspaceDiscrepancyReport,
    estimate_pathspace_discrepancy,
)
from src.diagnostics.probability_estimates import (
    ProbabilityEstimate,
    estimate_probability_exceedance,
)

__all__ = [
    "FixedTimeDiscrepancyReport",
    "PathspaceDiscrepancyReport",
    "ProbabilityEstimate",
    "estimate_fixed_time_discrepancy",
    "estimate_pathspace_discrepancy",
    "estimate_probability_exceedance",
]
