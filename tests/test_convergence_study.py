"""Unit tests for outer convergence-in-probability study orchestration."""

from __future__ import annotations

import pytest

from src.config.schemas import (
    BasisConfig,
    DiagnosticConfig,
    ExperimentConfig,
    GeneratorConfig,
    GraphDiscretizationConfig,
    IndependentProcessConfig,
    InteractionConfig,
    KernelConfig,
    ObservableConfig,
    ParticleSystemConfig,
    TimeGridConfig,
)
from src.experiments.run_convergence_study import run_convergence_study


def test_convergence_study_returns_probability_curves_per_n() -> None:
    """Study returns per-N discrepancy samples and probability estimates."""
    cfg = _small_test_config()

    result = run_convergence_study(cfg=cfg, epsilons=[0.05, 0.1, 0.2])

    assert result.n_values == [3, 5]
    assert result.outer_trials == 3
    assert result.epsilons == [0.05, 0.1, 0.2]
    assert len(result.by_n) == 2
    for n_entry in result.by_n:
        assert len(n_entry.trial_results) == 3
        assert len(n_entry.pathspace_samples) == 3
        assert len(n_entry.pathspace_probability_curve) == 3
        assert len(n_entry.fixed_time_probability_curves) == 2
        for curve in n_entry.fixed_time_probability_curves:
            assert len(curve.estimates) == 3


def test_convergence_study_is_reproducible_with_deterministic_seeds() -> None:
    """Repeated study runs with same inputs produce identical serialized output."""
    cfg = _small_test_config()

    result_a = run_convergence_study(cfg=cfg, epsilons=[0.1, 0.2])
    result_b = run_convergence_study(cfg=cfg, epsilons=[0.1, 0.2])

    assert result_a.as_dict() == result_b.as_dict()
    for n_entry in result_a.by_n:
        seed_values = [trial.seeds.trial_seed for trial in n_entry.trial_results]
        assert len(seed_values) == len(set(seed_values))


def test_convergence_study_raises_for_invalid_epsilons() -> None:
    """Negative thresholds fail fast with a clear validation error."""
    cfg = _small_test_config()
    with pytest.raises(ValueError, match="epsilons must be non-negative"):
        run_convergence_study(cfg=cfg, epsilons=[-0.1, 0.2])


def _small_test_config() -> ExperimentConfig:
    """Build a tiny config so trial loops remain fast in unit tests."""
    return ExperimentConfig(
        basis=BasisConfig(K=2, domain_length=1.0, boundary_condition="dirichlet"),
        generator=GeneratorConfig(nu=0.05, kappa=0.1),
        time_grid=TimeGridConfig(T=0.2, dt=0.1, num_steps=2),
        kernels=KernelConfig(
            drift_family="constant",
            drift_parameters={"value": 0.3},
            diffusion_family="constant",
            diffusion_parameters={"value": 0.15},
        ),
        interactions=InteractionConfig(),
        graph_discretization=GraphDiscretizationConfig(label_grid_size_M=4, quadrature_rule="uniform"),
        particle_system=ParticleSystemConfig(N_list=[3, 5], number_of_replicas_R=2, number_of_outer_trials_S=3),
        independent_process=IndependentProcessConfig(picard_max_iterations=3, picard_tolerance=1e-4),
        observables=ObservableConfig(
            track_path_functionals=True,
            include_fixed_time_empirical=True,
            include_probability_curves=True,
        ),
        diagnostics=DiagnosticConfig(
            fixed_diagnostic_times=[0.1, 0.2],
            output_directory="outputs/test",
            artifacts_directory="outputs/test/artifacts",
        ),
        random_seeds={"global": 11, "particle_system": 12, "independent_process": 13},
    )
