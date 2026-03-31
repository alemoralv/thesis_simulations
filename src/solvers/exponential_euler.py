"""Semigroup-aware exponential Euler stepping for modal dynamics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.solvers.time_grid import infer_dt


class DriftCallback(Protocol):
    """Protocol for nonlinear modal drift callbacks."""

    def __call__(self, state: np.ndarray, time: float) -> np.ndarray:
        """Evaluate drift at a modal state and time."""


class DiffusionCallback(Protocol):
    """Protocol for nonlinear modal diffusion callbacks."""

    def __call__(self, state: np.ndarray, time: float) -> np.ndarray:
        """Evaluate diffusion coefficient at a modal state and time."""


@dataclass(frozen=True)
class SemigroupFactors:
    """Precomputed componentwise semigroup factors.

    Args:
        linear_factor: ``exp(lambda_k * dt)`` for each retained mode.
        drift_factor: ``(exp(lambda_k * dt) - 1) / lambda_k`` with
            continuous extension ``dt`` when ``lambda_k = 0``.
    """

    linear_factor: np.ndarray
    drift_factor: np.ndarray


def precompute_semigroup_factors(linear_eigs: np.ndarray, dt: float) -> SemigroupFactors:
    """Precompute componentwise factors used by exponential Euler.

    Args:
        linear_eigs: Modal eigenvalues with shape ``(K,)``.
        dt: Positive time-step size.

    Returns:
        SemigroupFactors: Reusable linear and drift prefactors.

    Raises:
        ValueError: If input shapes or values are invalid.
    """
    eigs = np.asarray(linear_eigs, dtype=float)
    if eigs.ndim != 1 or eigs.shape[0] == 0:
        raise ValueError("linear_eigs must be a non-empty one-dimensional array.")
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive.")

    z = eigs * dt
    linear_factor = np.exp(z)
    drift_factor = np.empty_like(linear_factor)
    regular_mask = np.abs(eigs) > 1e-14
    drift_factor[regular_mask] = (linear_factor[regular_mask] - 1.0) / eigs[regular_mask]
    drift_factor[~regular_mask] = dt
    return SemigroupFactors(linear_factor=linear_factor, drift_factor=drift_factor)


class ExponentialEulerStepper:
    """Single-step exponential Euler integrator for modal systems.

    The update is applied componentwise in the modal basis:

    ``a_{n+1} = exp(Lambda dt) a_n + drift_factor * F_n
               + exp(Lambda dt) * G_n * DeltaW_n``

    where ``Lambda`` is diagonal with entries ``linear_eigs``.
    """

    def __init__(self, linear_eigs: np.ndarray, dt: float) -> None:
        """Initialize the stepper.

        Args:
            linear_eigs: Modal eigenvalues with shape ``(K,)``.
            dt: Positive fixed step size.
        """
        self._factors = precompute_semigroup_factors(linear_eigs=linear_eigs, dt=dt)
        self._num_modes = int(self._factors.linear_factor.shape[0])
        self.dt = float(dt)

    @property
    def factors(self) -> SemigroupFactors:
        """Return precomputed semigroup factors."""
        return self._factors

    def apply_linear_semigroup(self, state: np.ndarray) -> np.ndarray:
        """Apply ``exp(Lambda dt)`` to a state tensor.

        Args:
            state: Modal state with shape ``(..., K)``.

        Returns:
            np.ndarray: Semigroup-propagated state with shape ``(..., K)``.
        """
        state_array = _validate_modal_state(state, num_modes=self._num_modes, name="state")
        return state_array * self._factors.linear_factor

    def evaluate_drift_term(
        self,
        state: np.ndarray,
        time: float,
        drift_callback: DriftCallback,
    ) -> np.ndarray:
        """Evaluate the nonlinear drift contribution for one step.

        Args:
            state: Modal state at current time with shape ``(..., K)``.
            time: Current time.
            drift_callback: Nonlinear drift callback.

        Returns:
            np.ndarray: Drift term with shape ``(..., K)``.
        """
        state_array = _validate_modal_state(state, num_modes=self._num_modes, name="state")
        drift = drift_callback(state_array, float(time))
        drift_array = _validate_modal_state(drift, num_modes=self._num_modes, name="drift")
        return drift_array * self._factors.drift_factor

    def evaluate_diffusion_term(
        self,
        state: np.ndarray,
        time: float,
        diffusion_callback: DiffusionCallback,
        brownian_increment: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the nonlinear diffusion contribution for one step.

        Args:
            state: Modal state at current time with shape ``(..., K)``.
            time: Current time.
            diffusion_callback: Nonlinear diffusion callback.
            brownian_increment: Stochastic increment with shape ``(..., K)``.

        Returns:
            np.ndarray: Diffusion term with shape ``(..., K)``.
        """
        state_array = _validate_modal_state(state, num_modes=self._num_modes, name="state")
        diffusion = diffusion_callback(state_array, float(time))
        diffusion_array = _validate_modal_state(diffusion, num_modes=self._num_modes, name="diffusion")
        increment_array = _validate_modal_state(
            brownian_increment,
            num_modes=self._num_modes,
            name="brownian_increment",
        )
        if increment_array.shape != state_array.shape:
            raise ValueError(
                "brownian_increment must have the same shape as state "
                f"(got {increment_array.shape}, expected {state_array.shape})."
            )
        return self._factors.linear_factor * diffusion_array * increment_array

    def step(
        self,
        state: np.ndarray,
        time: float,
        drift_callback: DriftCallback,
        diffusion_callback: DiffusionCallback,
        brownian_increment: np.ndarray,
    ) -> np.ndarray:
        """Advance one exponential Euler step.

        Args:
            state: Modal state at the current time with shape ``(..., K)``.
            time: Current time.
            drift_callback: Nonlinear drift callback.
            diffusion_callback: Nonlinear diffusion callback.
            brownian_increment: Stochastic increment over this step with shape
                matching ``state``.

        Returns:
            np.ndarray: Updated state at the next time point.
        """
        linear_part = self.apply_linear_semigroup(state)
        drift_part = self.evaluate_drift_term(state, time, drift_callback)
        diffusion_part = self.evaluate_diffusion_term(
            state,
            time,
            diffusion_callback,
            brownian_increment,
        )
        return linear_part + drift_part + diffusion_part


def simulate_modal_system(
    *,
    initial_state: np.ndarray,
    time_grid: np.ndarray,
    linear_eigs: np.ndarray,
    drift_callback: DriftCallback,
    diffusion_callback: DiffusionCallback,
    brownian_increments: np.ndarray,
) -> np.ndarray:
    """Integrate a modal system over a fixed uniform time grid.

    Args:
        initial_state: Initial modal state with shape ``(..., K)``.
        time_grid: Uniform monotone grid of shape ``(num_steps + 1,)``.
        linear_eigs: Modal eigenvalues with shape ``(K,)``.
        drift_callback: Nonlinear drift callback.
        diffusion_callback: Nonlinear diffusion callback.
        brownian_increments: Stochastic increments with shape
            ``(num_steps, ..., K)`` where ``...`` matches ``initial_state``.

    Returns:
        np.ndarray: Trajectory tensor with shape ``(num_steps + 1, ..., K)``.

    Raises:
        ValueError: If any shape contracts are violated.
    """
    dt = infer_dt(time_grid)
    stepper = ExponentialEulerStepper(linear_eigs=linear_eigs, dt=dt)
    state0 = _validate_modal_state(initial_state, num_modes=stepper.factors.linear_factor.shape[0], name="state")

    increments = np.asarray(brownian_increments, dtype=float)
    num_steps = time_grid.shape[0] - 1
    expected_increment_shape = (num_steps, *state0.shape)
    if increments.shape != expected_increment_shape:
        raise ValueError(
            "brownian_increments must have shape (num_steps, *initial_state.shape) "
            f"(got {increments.shape}, expected {expected_increment_shape})."
        )

    trajectory = np.empty((num_steps + 1, *state0.shape), dtype=float)
    trajectory[0] = state0
    for step_idx in range(num_steps):
        trajectory[step_idx + 1] = stepper.step(
            state=trajectory[step_idx],
            time=float(time_grid[step_idx]),
            drift_callback=drift_callback,
            diffusion_callback=diffusion_callback,
            brownian_increment=increments[step_idx],
        )
    return trajectory


def _validate_modal_state(array: np.ndarray, *, num_modes: int, name: str) -> np.ndarray:
    """Validate a modal tensor shape contract.

    Args:
        array: Candidate array with modal axis at the end.
        num_modes: Expected modal dimension.
        name: Human-readable array name for error messages.

    Returns:
        np.ndarray: Cast array.
    """
    arr = np.asarray(array, dtype=float)
    if arr.ndim < 1:
        raise ValueError(f"{name} must have at least one dimension.")
    if arr.shape[-1] != num_modes:
        raise ValueError(
            f"{name} must have modal axis size {num_modes} on the last dimension "
            f"(got {arr.shape[-1]})."
        )
    return arr


__all__ = [
    "DiffusionCallback",
    "DriftCallback",
    "ExponentialEulerStepper",
    "SemigroupFactors",
    "precompute_semigroup_factors",
    "simulate_modal_system",
]
