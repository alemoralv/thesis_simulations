"""Solver components for semigroup-aware time integration."""

from src.solvers.exponential_euler import (
    DiffusionCallback,
    DriftCallback,
    ExponentialEulerStepper,
    SemigroupFactors,
    precompute_semigroup_factors,
    simulate_modal_system,
)
from src.solvers.picard_limit import (
    ConvergenceDiagnostic,
    EmpiricalPathLawSummary,
    LawSummaryBuilder,
    LawSummaryRepresentation,
    PicardFixedPointDiagnostics,
    PicardLimitResult,
    build_effective_coefficients,
    default_picard_delta,
    run_picard_limit,
    simulate_picard_iteration,
)
from src.solvers.time_grid import build_time_grid, infer_dt

__all__ = [
    "ConvergenceDiagnostic",
    "DiffusionCallback",
    "DriftCallback",
    "EmpiricalPathLawSummary",
    "ExponentialEulerStepper",
    "LawSummaryBuilder",
    "LawSummaryRepresentation",
    "PicardFixedPointDiagnostics",
    "PicardLimitResult",
    "SemigroupFactors",
    "build_effective_coefficients",
    "build_time_grid",
    "default_picard_delta",
    "infer_dt",
    "precompute_semigroup_factors",
    "run_picard_limit",
    "simulate_modal_system",
    "simulate_picard_iteration",
]
