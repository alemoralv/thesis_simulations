"""Baseline default configuration values for flagship experiments."""

from __future__ import annotations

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

FLAGSHIP_BASELINE_CONFIG = ExperimentConfig(
    basis=BasisConfig(
        K=32,
        domain_length=1.0,
        boundary_condition="dirichlet",
    ),
    generator=GeneratorConfig(
        nu=0.05,
        kappa=0.1,
    ),
    time_grid=TimeGridConfig(
        T=1.0,
        dt=0.01,
        num_steps=100,
    ),
    kernels=KernelConfig(
        drift_family="gaussian",
        drift_parameters={"bandwidth": 0.2, "amplitude": 1.0},
        diffusion_family="constant",
        diffusion_parameters={"value": 0.3},
    ),
    interactions=InteractionConfig(
        drift_family="saturated_tanh",
        diffusion_family="saturated_tanh",
        diffusion_output="diagonal",
        drift_amplitude=0.8,
        drift_scale=1.0,
        drift_pair_scale=1.0,
        diffusion_floor=0.15,
        diffusion_amplitude=0.4,
        diffusion_scale=1.0,
        diffusion_pair_scale=1.0,
        mode_decay_rate=0.05,
    ),
    graph_discretization=GraphDiscretizationConfig(
        label_grid_size_M=64,
        quadrature_rule="uniform",
    ),
    particle_system=ParticleSystemConfig(
        N_list=[64, 128, 256],
        number_of_replicas_R=20,
        number_of_outer_trials_S=10,
    ),
    independent_process=IndependentProcessConfig(
        picard_max_iterations=25,
        picard_tolerance=1e-5,
    ),
    observables=ObservableConfig(
        track_path_functionals=True,
        include_fixed_time_empirical=True,
        include_probability_curves=True,
    ),
    diagnostics=DiagnosticConfig(
        fixed_diagnostic_times=[0.25, 0.5, 0.75, 1.0],
        output_directory="outputs/flagship",
        artifacts_directory="outputs/flagship/artifacts",
    ),
    random_seeds={
        "global": 1234,
        "particle_system": 2345,
        "independent_process": 3456,
    },
)


def get_default_config() -> ExperimentConfig:
    """Return a deep copy of the baseline flagship configuration.

    Returns:
        ExperimentConfig: A detached copy of the baseline configuration.
    """
    return FLAGSHIP_BASELINE_CONFIG.model_copy(deep=True)


__all__ = ["FLAGSHIP_BASELINE_CONFIG", "get_default_config"]
