"""Time-grid helpers for fixed-step modal simulations."""

from __future__ import annotations

import numpy as np


def build_time_grid(*, T: float, dt: float, num_steps: int | None = None) -> np.ndarray:
    """Create a uniform time grid for simulation routines.

    Args:
        T: Final simulation horizon.
        dt: Positive time-step size.
        num_steps: Optional explicit number of steps. If omitted, inferred from
            ``T / dt`` with a small consistency tolerance.

    Returns:
        np.ndarray: Monotone grid of shape ``(num_steps + 1,)`` from ``0`` to ``T``.

    Raises:
        ValueError: If any input is invalid or inconsistent.
    """
    if T <= 0.0:
        raise ValueError("T must be strictly positive.")
    if dt <= 0.0:
        raise ValueError("dt must be strictly positive.")

    if num_steps is None:
        inferred = int(round(T / dt))
        tolerance = max(1e-12, 1e-10 * T)
        if abs(inferred * dt - T) > tolerance:
            raise ValueError("T / dt must be approximately an integer when num_steps is omitted.")
        num_steps = inferred
    elif num_steps <= 0:
        raise ValueError("num_steps must be positive.")

    tolerance = max(1e-12, 1e-10 * T)
    if abs(num_steps * dt - T) > tolerance:
        raise ValueError("num_steps * dt must equal T within tolerance.")

    return np.linspace(0.0, T, num_steps + 1, dtype=float)


def infer_dt(time_grid: np.ndarray) -> float:
    """Infer and validate uniform ``dt`` from a time grid.

    Args:
        time_grid: Candidate simulation grid of shape ``(n+1,)``.

    Returns:
        float: Uniform step size.

    Raises:
        ValueError: If the grid is malformed or non-uniform.
    """
    grid = np.asarray(time_grid, dtype=float)
    if grid.ndim != 1:
        raise ValueError("time_grid must be one-dimensional.")
    if grid.shape[0] < 2:
        raise ValueError("time_grid must contain at least two points.")
    if not np.all(np.diff(grid) > 0.0):
        raise ValueError("time_grid must be strictly increasing.")

    steps = np.diff(grid)
    dt = float(steps[0])
    if not np.allclose(steps, dt, rtol=0.0, atol=max(1e-12, 1e-10 * dt)):
        raise ValueError("time_grid must be uniformly spaced.")
    return dt


__all__ = ["build_time_grid", "infer_dt"]
