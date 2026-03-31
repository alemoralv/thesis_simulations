"""Unit tests for bounded Lipschitz modal interaction maps."""

from __future__ import annotations

import numpy as np
import pytest

from src.config.schemas import InteractionConfig
from src.dynamics.interactions import (
    diffusion_bounds,
    diffusion_global_lipschitz_upper_bound,
    drift_bound,
    drift_global_lipschitz_upper_bound,
    g_modal,
    h_modal,
)
from src.utils.randomness import make_rng


def test_modal_interactions_shape_expected_case() -> None:
    """Pairwise interactions return one modal coefficient per retained mode."""
    params = InteractionConfig()
    x = np.array([0.2, -0.4, 0.1, 1.0], dtype=float)
    y = np.array([-0.1, 0.3, -0.8, 0.2], dtype=float)

    drift_value = g_modal(x, y, params)
    diffusion_value = h_modal(x, y, params)

    assert drift_value.shape == x.shape
    assert diffusion_value.shape == x.shape


def test_modal_interactions_boundedness_numerical_edge_case() -> None:
    """Sampled inputs satisfy the configured per-mode interaction bounds."""
    params = InteractionConfig(mode_decay_rate=0.0)
    rng = make_rng(42)
    num_modes = 7
    samples = rng.normal(size=(1000, num_modes))

    drift_abs_bound = drift_bound(params, num_modes=num_modes)
    diffusion_lower, diffusion_upper = diffusion_bounds(params, num_modes=num_modes)

    for idx in range(samples.shape[0] - 1):
        x = samples[idx]
        y = samples[idx + 1]
        drift_value = g_modal(x, y, params)
        diffusion_value = h_modal(x, y, params)

        assert np.all(np.abs(drift_value) <= drift_abs_bound + 1e-12)
        assert np.all(diffusion_value >= diffusion_lower - 1e-12)
        assert np.all(diffusion_value <= diffusion_upper + 1e-12)


def test_modal_interactions_lipschitz_sanity_expected_case() -> None:
    """Empirical secant slopes stay below analytic global Lipschitz bounds."""
    params = InteractionConfig(
        drift_amplitude=0.9,
        drift_scale=0.7,
        drift_pair_scale=1.1,
        diffusion_floor=0.2,
        diffusion_amplitude=0.5,
        diffusion_scale=1.3,
        diffusion_pair_scale=0.8,
        mode_decay_rate=0.03,
    )
    rng = make_rng(7)
    num_modes = 5
    drift_lipschitz = drift_global_lipschitz_upper_bound(params, num_modes=num_modes)
    diffusion_lipschitz = diffusion_global_lipschitz_upper_bound(params, num_modes=num_modes)

    for _ in range(600):
        x1 = rng.normal(size=num_modes)
        y1 = rng.normal(size=num_modes)
        x2 = rng.normal(size=num_modes)
        y2 = rng.normal(size=num_modes)

        input_delta = np.concatenate((x1 - x2, y1 - y2))
        input_norm = float(np.linalg.norm(input_delta))
        if input_norm < 1e-12:
            continue

        drift_ratio = float(np.linalg.norm(g_modal(x1, y1, params) - g_modal(x2, y2, params)) / input_norm)
        diffusion_ratio = float(np.linalg.norm(h_modal(x1, y1, params) - h_modal(x2, y2, params)) / input_norm)

        assert drift_ratio <= drift_lipschitz + 1e-10
        assert diffusion_ratio <= diffusion_lipschitz + 1e-10


def test_modal_interactions_reject_shape_mismatch_failure_case() -> None:
    """Mismatched modal vectors are rejected by interaction maps."""
    params = InteractionConfig()
    with pytest.raises(ValueError, match="share shape"):
        _ = g_modal(np.zeros(3), np.zeros(4), params)
