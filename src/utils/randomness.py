"""Reproducible random-number helpers for simulation components.

This module centralizes seed handling and shape validation so stochastic modules
can remain deterministic under fixed seeds.
"""

from __future__ import annotations

import numpy as np


def make_rng(seed: int) -> np.random.Generator:
    """Build a reproducible random generator from a non-negative seed.

    Args:
        seed: Non-negative integer seed.

    Returns:
        np.random.Generator: NumPy random generator using PCG64.

    Raises:
        ValueError: If seed is negative.
    """
    if seed < 0:
        raise ValueError("seed must be non-negative.")
    return np.random.default_rng(seed)


def spawn_child_rngs(base_seed: int, count: int) -> list[np.random.Generator]:
    """Spawn independent child generators from a single base seed.

    Args:
        base_seed: Non-negative seed used to initialize a `SeedSequence`.
        count: Number of child generators to create.

    Returns:
        list[np.random.Generator]: Independent child generators.

    Raises:
        ValueError: If `count <= 0` or `base_seed` is negative.
    """
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    if count <= 0:
        raise ValueError("count must be positive.")

    seed_sequence = np.random.SeedSequence(base_seed)
    child_sequences = seed_sequence.spawn(count)
    return [np.random.default_rng(child) for child in child_sequences]


def assert_shape(name: str, arr: np.ndarray, expected: tuple[int, ...]) -> None:
    """Validate an array shape against an explicit contract.

    Args:
        name: Human-readable array name for error messages.
        arr: Array to validate.
        expected: Expected shape tuple.

    Raises:
        ValueError: If the shape does not match `expected`.
    """
    if arr.shape != expected:
        raise ValueError(f"{name} has shape {arr.shape}, expected {expected}.")


__all__ = ["assert_shape", "make_rng", "spawn_child_rngs"]
