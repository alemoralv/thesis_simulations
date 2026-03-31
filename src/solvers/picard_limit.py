"""Picard solver for independent-process approximation on discretized labels.

The implemented numerical object for the law family is an empirical, label-indexed
path ensemble with shape ``(R, M, T, K)``:

- ``R`` independent replicas,
- ``M`` label points ``alpha_m`` in ``[0, 1]``,
- ``T`` time-grid points,
- ``K`` retained modal coordinates.

At Picard iterate ``q`` we approximate ``mu_alpha`` by empirical samples from
``Y^{(q)}(alpha_m)`` and evaluate coefficient integrals with a label quadrature:

``sum_{j=1}^M w_j * W(alpha_m, beta_j) * E_q[g(x, Y_t^{beta_j})]``,
``sum_{j=1}^M w_j * What(alpha_m, beta_j) * E_q[h(x, Y_t^{beta_j})]``,

where empirical expectations are Monte Carlo averages over replica index.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np

from src.observables.law_summary import (
    AveragedPathLawSurrogate,
    LabelIndexedPathEnsemble,
    average_path_ensemble_over_labels,
)
from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.time_grid import infer_dt

PairwiseInteractionMap = Callable[[np.ndarray, np.ndarray], np.ndarray]


class LawSummaryRepresentation(Protocol):
    """Protocol for swappable Picard law-summary representations.

    Any representation used by the Picard solver must expose conditional
    expectations of pairwise interactions against the current iterate law at a
    fixed beta label and time index.
    """

    def conditional_expectation(
        self,
        *,
        state: np.ndarray,
        beta_index: int,
        time_index: int,
        interaction_map: PairwiseInteractionMap,
    ) -> np.ndarray:
        """Return E[interaction_map(state, Y_t^{beta})] under this summary."""


@dataclass(frozen=True)
class EmpiricalPathLawSummary:
    """Empirical path-summary representation for Picard iterations.

    Args:
        modal_paths: Replica trajectories with shape ``(R, M, T, K)``.
    """

    modal_paths: np.ndarray

    def __post_init__(self) -> None:
        """Validate path-tensor shape for summary operations."""
        paths = np.asarray(self.modal_paths, dtype=float)
        if paths.ndim != 4:
            raise ValueError("modal_paths must have shape (R, M, T, K).")
        if np.any(np.array(paths.shape) <= 0):
            raise ValueError("modal_paths dimensions must all be positive.")
        object.__setattr__(self, "modal_paths", paths)

    def conditional_expectation(
        self,
        *,
        state: np.ndarray,
        beta_index: int,
        time_index: int,
        interaction_map: PairwiseInteractionMap,
    ) -> np.ndarray:
        """Estimate conditional expectation via replica averaging.

        Args:
            state: Current state ``x`` with shape ``(K,)``.
            beta_index: Fixed beta-label index.
            time_index: Fixed time index.
            interaction_map: Pairwise interaction map.

        Returns:
            np.ndarray: Empirical average with shape ``(K,)``.
        """
        x = np.asarray(state, dtype=float)
        if x.ndim != 1:
            raise ValueError("state must have shape (K,).")
        if beta_index < 0 or beta_index >= self.modal_paths.shape[1]:
            raise ValueError("beta_index out of bounds.")
        if time_index < 0 or time_index >= self.modal_paths.shape[2]:
            raise ValueError("time_index out of bounds.")

        samples = self.modal_paths[:, beta_index, time_index, :]
        expected_shape = (x.shape[0],)
        values = np.empty((samples.shape[0], x.shape[0]), dtype=float)
        for rep_idx in range(samples.shape[0]):
            value = np.asarray(interaction_map(x, samples[rep_idx]), dtype=float)
            if value.shape != expected_shape:
                raise ValueError(
                    "interaction_map must return shape (K,), "
                    f"got {value.shape} for K={x.shape[0]}."
                )
            values[rep_idx] = value
        return values.mean(axis=0)


LawSummaryBuilder = Callable[[np.ndarray], LawSummaryRepresentation]
ConvergenceDiagnostic = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class PicardFixedPointDiagnostics:
    """Stopping and fixed-point diagnostics for the Picard iteration loop."""

    converged: bool
    stopping_reason: Literal["tolerance_reached", "max_iterations_reached"]
    iterations_completed: int
    tolerance: float
    final_delta: float


@dataclass(frozen=True)
class PicardLimitResult:
    """Structured output of independent-process Picard iteration."""

    label_ensemble: LabelIndexedPathEnsemble
    averaged_law: AveragedPathLawSurrogate
    convergence_history: np.ndarray
    diagnostics: PicardFixedPointDiagnostics


def build_effective_coefficients(
    *,
    alpha_index: int,
    time_index: int,
    state: np.ndarray,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    quadrature_weights: np.ndarray,
    summary: LawSummaryRepresentation,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
) -> tuple[np.ndarray, np.ndarray]:
    """Build effective drift/diffusion coefficients by beta-label quadrature.

    Args:
        alpha_index: Alpha-label index for the current decoupled solve.
        time_index: Time index where coefficients are evaluated.
        state: Current modal state ``x`` with shape ``(K,)``.
        drift_kernel_matrix: Discretized drift kernel ``W(alpha_m, beta_j)``.
        diffusion_kernel_matrix: Discretized diffusion kernel ``What(alpha_m, beta_j)``.
        quadrature_weights: Beta-quadrature weights ``w_j``.
        summary: Current iterate law-summary representation.
        drift_interaction_map: Pairwise drift interaction map.
        diffusion_interaction_map: Pairwise diffusion interaction map.

    Returns:
        tuple[np.ndarray, np.ndarray]: Effective drift and diffusion vectors, each
        with shape ``(K,)``.
    """
    x = np.asarray(state, dtype=float)
    if x.ndim != 1:
        raise ValueError("state must have shape (K,).")
    num_labels = drift_kernel_matrix.shape[0]
    if alpha_index < 0 or alpha_index >= num_labels:
        raise ValueError("alpha_index out of bounds.")

    drift_effective = np.zeros_like(x)
    diffusion_effective = np.zeros_like(x)
    for beta_index in range(num_labels):
        weight = quadrature_weights[beta_index]
        drift_expectation = summary.conditional_expectation(
            state=x,
            beta_index=beta_index,
            time_index=time_index,
            interaction_map=drift_interaction_map,
        )
        diffusion_expectation = summary.conditional_expectation(
            state=x,
            beta_index=beta_index,
            time_index=time_index,
            interaction_map=diffusion_interaction_map,
        )
        drift_effective += (
            weight * drift_kernel_matrix[alpha_index, beta_index] * drift_expectation
        )
        diffusion_effective += (
            weight
            * diffusion_kernel_matrix[alpha_index, beta_index]
            * diffusion_expectation
        )
    return drift_effective, diffusion_effective


def simulate_picard_iteration(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    stepper: ExponentialEulerStepper,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    quadrature_weights: np.ndarray,
    brownian_increments: np.ndarray,
    summary: LawSummaryRepresentation,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
) -> np.ndarray:
    """Simulate one full Picard iteration under frozen summary coefficients.

    Args:
        initial_modal_states: Initial states with shape ``(R, M, K)``.
        time_grid: Uniform time grid with shape ``(T,)``.
        stepper: Exponential-Euler stepper.
        drift_kernel_matrix: Matrix ``W(alpha_m, beta_j)`` with shape ``(M, M)``.
        diffusion_kernel_matrix: Matrix ``What(alpha_m, beta_j)`` with shape ``(M, M)``.
        quadrature_weights: Beta-quadrature weights with shape ``(M,)``.
        brownian_increments: Brownian increments with shape ``(T-1, R, M, K)``.
        summary: Law-summary object for current iterate.
        drift_interaction_map: Pairwise drift interaction map.
        diffusion_interaction_map: Pairwise diffusion interaction map.

    Returns:
        np.ndarray: Next iterate paths with shape ``(R, M, T, K)``.
    """
    states0 = np.asarray(initial_modal_states, dtype=float)
    if states0.ndim != 3:
        raise ValueError("initial_modal_states must have shape (R, M, K).")
    num_replicas, num_labels, num_modes = states0.shape

    num_steps = time_grid.shape[0] - 1
    increments = np.asarray(brownian_increments, dtype=float)
    expected_increment_shape = (num_steps, num_replicas, num_labels, num_modes)
    if increments.shape != expected_increment_shape:
        raise ValueError(
            "brownian_increments must have shape (num_steps, R, M, K) "
            f"(got {increments.shape}, expected {expected_increment_shape})."
        )

    paths = np.empty((num_replicas, num_labels, num_steps + 1, num_modes), dtype=float)
    paths[:, :, 0, :] = states0
    linear_factor = stepper.factors.linear_factor
    drift_factor = stepper.factors.drift_factor

    for step_idx in range(num_steps):
        current = paths[:, :, step_idx, :]
        for rep_idx in range(num_replicas):
            for alpha_idx in range(num_labels):
                x = current[rep_idx, alpha_idx]
                drift_effective, diffusion_effective = build_effective_coefficients(
                    alpha_index=alpha_idx,
                    time_index=step_idx,
                    state=x,
                    drift_kernel_matrix=drift_kernel_matrix,
                    diffusion_kernel_matrix=diffusion_kernel_matrix,
                    quadrature_weights=quadrature_weights,
                    summary=summary,
                    drift_interaction_map=drift_interaction_map,
                    diffusion_interaction_map=diffusion_interaction_map,
                )
                paths[rep_idx, alpha_idx, step_idx + 1, :] = (
                    linear_factor * x
                    + drift_factor * drift_effective
                    + linear_factor * diffusion_effective * increments[step_idx, rep_idx, alpha_idx]
                )
    return paths


def default_picard_delta(previous_paths: np.ndarray, next_paths: np.ndarray) -> float:
    """Compute iterate-to-iterate delta using empirical means by label/time.

    The diagnostic is:
        ``max_{m,n,k} |mean_r X^{q+1}_{r,m,n,k} - mean_r X^{q}_{r,m,n,k}|``.
    """
    prev_mean = np.asarray(previous_paths, dtype=float).mean(axis=0)
    next_mean = np.asarray(next_paths, dtype=float).mean(axis=0)
    return float(np.max(np.abs(next_mean - prev_mean)))


def run_picard_limit(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    linear_eigs: np.ndarray,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
    brownian_increments: np.ndarray,
    labels: np.ndarray | None = None,
    quadrature_weights: np.ndarray | None = None,
    max_iterations: int = 30,
    tolerance: float = 1e-6,
    initial_law_paths: np.ndarray | None = None,
    summary_builder: LawSummaryBuilder | None = None,
    convergence_diagnostic: ConvergenceDiagnostic | None = None,
) -> PicardLimitResult:
    """Run Picard iteration for the independent-process approximation.

    Args:
        initial_modal_states: Initial states with shape ``(R, M, K)`` or ``(M, K)``.
        time_grid: Uniform time grid with shape ``(T,)``.
        linear_eigs: Modal eigenvalues with shape ``(K,)``.
        drift_kernel_matrix: Matrix ``W(alpha_m, beta_j)`` with shape ``(M, M)``.
        diffusion_kernel_matrix: Matrix ``What(alpha_m, beta_j)`` with shape ``(M, M)``.
        drift_interaction_map: Pairwise drift interaction map.
        diffusion_interaction_map: Pairwise diffusion interaction map.
        brownian_increments: Brownian increments with shape ``(T-1, R, M, K)``.
        labels: Optional explicit label grid with shape ``(M,)``.
        quadrature_weights: Optional quadrature weights with shape ``(M,)``.
            Defaults to uniform weights.
        max_iterations: Maximum Picard iterations.
        tolerance: Stopping tolerance for convergence diagnostic.
        initial_law_paths: Optional initial law-family guess with shape ``(R, M, T, K)``.
            If omitted, use paths constant in time at initial states.
        summary_builder: Optional callable to build the summary representation.
        convergence_diagnostic: Optional iterate distance callback.

    Returns:
        PicardLimitResult: Label-indexed ensemble, averaged-law surrogate,
        convergence history, and fixed-point diagnostics.
    """
    if max_iterations <= 0:
        raise ValueError("max_iterations must be positive.")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be strictly positive.")

    dt = infer_dt(time_grid)
    stepper = ExponentialEulerStepper(linear_eigs=np.asarray(linear_eigs, dtype=float), dt=dt)

    initial_states = _normalize_initial_states(initial_modal_states)
    num_replicas, num_labels, num_modes = initial_states.shape
    _validate_kernel_matrices(
        drift_kernel_matrix=drift_kernel_matrix,
        diffusion_kernel_matrix=diffusion_kernel_matrix,
        num_labels=num_labels,
    )
    _validate_brownian_increments(
        brownian_increments=brownian_increments,
        num_steps=time_grid.shape[0] - 1,
        num_replicas=num_replicas,
        num_labels=num_labels,
        num_modes=num_modes,
    )

    labels_array = _default_labels(num_labels) if labels is None else _validate_labels(labels, num_labels)
    weights = (
        np.full((num_labels,), 1.0 / float(num_labels), dtype=float)
        if quadrature_weights is None
        else _validate_weights(quadrature_weights, num_labels)
    )

    summary_factory = summary_builder or (lambda paths: EmpiricalPathLawSummary(paths))
    delta_fn = convergence_diagnostic or default_picard_delta
    current_paths = (
        _default_initial_law_paths(initial_states, time_grid.shape[0])
        if initial_law_paths is None
        else _validate_initial_law_paths(initial_law_paths, initial_states, time_grid.shape[0])
    )

    history: list[float] = []
    converged = False
    final_delta = float("inf")
    iterations_completed = 0
    for iteration in range(1, max_iterations + 1):
        summary = summary_factory(current_paths)
        next_paths = simulate_picard_iteration(
            initial_modal_states=initial_states,
            time_grid=np.asarray(time_grid, dtype=float),
            stepper=stepper,
            drift_kernel_matrix=np.asarray(drift_kernel_matrix, dtype=float),
            diffusion_kernel_matrix=np.asarray(diffusion_kernel_matrix, dtype=float),
            quadrature_weights=weights,
            brownian_increments=np.asarray(brownian_increments, dtype=float),
            summary=summary,
            drift_interaction_map=drift_interaction_map,
            diffusion_interaction_map=diffusion_interaction_map,
        )
        final_delta = float(delta_fn(current_paths, next_paths))
        history.append(final_delta)
        current_paths = next_paths
        iterations_completed = iteration
        if final_delta <= tolerance:
            converged = True
            break

    ensemble = LabelIndexedPathEnsemble(
        labels=labels_array,
        time_grid=np.asarray(time_grid, dtype=float),
        modal_paths=current_paths,
    )
    averaged = average_path_ensemble_over_labels(ensemble)
    diagnostics = PicardFixedPointDiagnostics(
        converged=converged,
        stopping_reason="tolerance_reached" if converged else "max_iterations_reached",
        iterations_completed=iterations_completed,
        tolerance=float(tolerance),
        final_delta=final_delta,
    )
    return PicardLimitResult(
        label_ensemble=ensemble,
        averaged_law=averaged,
        convergence_history=np.asarray(history, dtype=float),
        diagnostics=diagnostics,
    )


def _normalize_initial_states(initial_modal_states: np.ndarray) -> np.ndarray:
    """Normalize initial states to shape ``(R, M, K)``."""
    states = np.asarray(initial_modal_states, dtype=float)
    if states.ndim == 2:
        return states[None, :, :]
    if states.ndim == 3:
        return states
    raise ValueError("initial_modal_states must have shape (M, K) or (R, M, K).")


def _validate_kernel_matrices(
    *,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    num_labels: int,
) -> None:
    """Validate kernel matrix shapes against the label count."""
    drift = np.asarray(drift_kernel_matrix, dtype=float)
    diffusion = np.asarray(diffusion_kernel_matrix, dtype=float)
    expected = (num_labels, num_labels)
    if drift.shape != expected:
        raise ValueError(f"drift_kernel_matrix must have shape {expected}, got {drift.shape}.")
    if diffusion.shape != expected:
        raise ValueError(
            f"diffusion_kernel_matrix must have shape {expected}, got {diffusion.shape}."
        )


def _validate_brownian_increments(
    *,
    brownian_increments: np.ndarray,
    num_steps: int,
    num_replicas: int,
    num_labels: int,
    num_modes: int,
) -> None:
    """Validate Brownian increment tensor shape."""
    increments = np.asarray(brownian_increments, dtype=float)
    expected = (num_steps, num_replicas, num_labels, num_modes)
    if increments.shape != expected:
        raise ValueError(
            "brownian_increments must have shape (num_steps, R, M, K) "
            f"(got {increments.shape}, expected {expected})."
        )


def _validate_labels(labels: np.ndarray, num_labels: int) -> np.ndarray:
    """Validate explicit label grid."""
    label_array = np.asarray(labels, dtype=float)
    if label_array.shape != (num_labels,):
        raise ValueError(f"labels must have shape ({num_labels},), got {label_array.shape}.")
    if np.any(label_array < 0.0) or np.any(label_array > 1.0):
        raise ValueError("labels must lie in [0, 1].")
    return label_array


def _default_labels(num_labels: int) -> np.ndarray:
    """Build midpoint labels over ``[0, 1]``."""
    return (np.arange(num_labels, dtype=float) + 0.5) / float(num_labels)


def _validate_weights(weights: np.ndarray, num_labels: int) -> np.ndarray:
    """Validate quadrature weights for beta-label integration."""
    weight_array = np.asarray(weights, dtype=float)
    if weight_array.shape != (num_labels,):
        raise ValueError(
            f"quadrature_weights must have shape ({num_labels},), got {weight_array.shape}."
        )
    if np.any(weight_array < 0.0):
        raise ValueError("quadrature_weights must be non-negative.")
    if weight_array.sum() <= 0.0:
        raise ValueError("quadrature_weights must sum to a positive value.")
    return weight_array


def _default_initial_law_paths(initial_states: np.ndarray, num_times: int) -> np.ndarray:
    """Create a time-constant initial Picard law-family guess."""
    return np.repeat(initial_states[:, :, None, :], repeats=num_times, axis=2)


def _validate_initial_law_paths(
    initial_law_paths: np.ndarray,
    initial_states: np.ndarray,
    num_times: int,
) -> np.ndarray:
    """Validate optional initial law-family guess tensor."""
    paths = np.asarray(initial_law_paths, dtype=float)
    expected_shape = (
        initial_states.shape[0],
        initial_states.shape[1],
        num_times,
        initial_states.shape[2],
    )
    if paths.shape != expected_shape:
        raise ValueError(
            "initial_law_paths must have shape (R, M, T, K) "
            f"(got {paths.shape}, expected {expected_shape})."
        )
    return paths


__all__ = [
    "ConvergenceDiagnostic",
    "EmpiricalPathLawSummary",
    "LawSummaryBuilder",
    "LawSummaryRepresentation",
    "PicardFixedPointDiagnostics",
    "PicardLimitResult",
    "build_effective_coefficients",
    "default_picard_delta",
    "run_picard_limit",
    "simulate_picard_iteration",
]
