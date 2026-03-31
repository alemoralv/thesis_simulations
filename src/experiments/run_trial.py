"""Single outer trial orchestration for convergence diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config.schemas import ExperimentConfig
from src.dgm.discretization import build_label_grid, discretize_kernel
from src.diagnostics.fixed_time_discrepancy import estimate_fixed_time_discrepancy
from src.diagnostics.pathspace_discrepancy import estimate_pathspace_discrepancy
from src.dynamics.interactions import g_modal, h_modal
from src.dynamics.noise import (
    generate_independent_replica_brownian_increments,
    generate_particle_brownian_increments,
    identity_modal_covariance,
)
from src.dynamics.particle_system import simulate_particle_system_single_n
from src.observables.test_functions import (
    build_default_fixed_time_test_bank,
    build_default_path_test_bank,
)
from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.picard_limit import run_picard_limit
from src.solvers.time_grid import build_time_grid
from src.utils.randomness import make_rng


@dataclass(frozen=True)
class PathspaceTrialDiagnostics:
    """Serializable path-space discrepancy snapshot for one trial."""

    test_names: list[str]
    discrepancies: list[float]
    max_discrepancy: float
    mean_abs_discrepancy: float

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "test_names": self.test_names,
            "discrepancies": self.discrepancies,
            "max_discrepancy": self.max_discrepancy,
            "mean_abs_discrepancy": self.mean_abs_discrepancy,
        }


@dataclass(frozen=True)
class FixedTimeTrialDiagnostics:
    """Serializable fixed-time discrepancy snapshot for one time."""

    time: float
    test_names: list[str]
    discrepancies: list[float]
    max_discrepancy: float
    mean_abs_discrepancy: float

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "time": self.time,
            "test_names": self.test_names,
            "discrepancies": self.discrepancies,
            "max_discrepancy": self.max_discrepancy,
            "mean_abs_discrepancy": self.mean_abs_discrepancy,
        }


@dataclass(frozen=True)
class TrialSeedBundle:
    """Deterministic seed bundle for one ``(N, trial_index)`` pair."""

    trial_seed: int
    particle_seed: int
    independent_seed: int
    initial_seed: int

    def as_dict(self) -> dict[str, int]:
        """Return a JSON-serializable representation."""
        return {
            "trial_seed": self.trial_seed,
            "particle_seed": self.particle_seed,
            "independent_seed": self.independent_seed,
            "initial_seed": self.initial_seed,
        }


@dataclass(frozen=True)
class TrialResult:
    """Structured result for one outer trial at fixed particle size ``N``."""

    n_particles: int
    trial_index: int
    seeds: TrialSeedBundle
    pathspace: PathspaceTrialDiagnostics
    fixed_time: list[FixedTimeTrialDiagnostics]
    picard_converged: bool
    picard_iterations: int
    picard_final_delta: float

    def as_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation."""
        return {
            "n_particles": self.n_particles,
            "trial_index": self.trial_index,
            "seeds": self.seeds.as_dict(),
            "pathspace": self.pathspace.as_dict(),
            "fixed_time": [entry.as_dict() for entry in self.fixed_time],
            "picard_converged": self.picard_converged,
            "picard_iterations": self.picard_iterations,
            "picard_final_delta": self.picard_final_delta,
        }


def run_trial(
    *,
    cfg: ExperimentConfig,
    n_particles: int,
    trial_index: int,
    base_seed: int | None = None,
) -> TrialResult:
    """Run one outer trial for convergence diagnostics at fixed ``N``.

    Args:
        cfg: Typed experiment configuration.
        n_particles: Particle-system size ``N``.
        trial_index: Zero-based outer-trial index.
        base_seed: Optional deterministic seed anchor. Defaults to
            ``cfg.random_seeds["global"]`` when present, otherwise ``0``.

    Returns:
        TrialResult: Serializable discrepancy and solver diagnostics.
    """
    if n_particles <= 0:
        raise ValueError("n_particles must be positive.")
    if trial_index < 0:
        raise ValueError("trial_index must be non-negative.")

    resolved_seed = int(base_seed if base_seed is not None else cfg.random_seeds.get("global", 0))
    seeds = _build_trial_seed_bundle(
        base_seed=resolved_seed,
        n_particles=n_particles,
        trial_index=trial_index,
        particle_anchor_seed=cfg.random_seeds.get("particle_system", 0),
        independent_anchor_seed=cfg.random_seeds.get("independent_process", 0),
        initial_anchor_seed=cfg.random_seeds.get("global", 0),
    )

    num_modes = cfg.basis.K
    num_labels = cfg.graph_discretization.label_grid_size_M
    num_replicas = cfg.particle_system.number_of_replicas_R

    time_grid = build_time_grid(T=cfg.time_grid.T, dt=cfg.time_grid.dt, num_steps=cfg.time_grid.num_steps)
    linear_eigs = _build_modal_eigenvalues(
        num_modes=num_modes,
        nu=cfg.generator.nu,
        kappa=cfg.generator.kappa,
        domain_length=cfg.basis.domain_length,
        boundary_condition=cfg.basis.boundary_condition,
    )

    drift_kernel = _build_kernel_from_config(
        family=cfg.kernels.drift_family,
        parameters=cfg.kernels.drift_parameters,
    )
    diffusion_kernel = _build_kernel_from_config(
        family=cfg.kernels.diffusion_family,
        parameters=cfg.kernels.diffusion_parameters,
    )

    alpha_particles = build_label_grid(n_particles, convention="midpoint")
    alpha_labels = build_label_grid(num_labels, convention="midpoint")
    adjacency = discretize_kernel(drift_kernel, alpha_particles, alpha_particles)
    adjacency_hat = discretize_kernel(diffusion_kernel, alpha_particles, alpha_particles)
    drift_kernel_labels = discretize_kernel(drift_kernel, alpha_labels, alpha_labels)
    diffusion_kernel_labels = discretize_kernel(diffusion_kernel, alpha_labels, alpha_labels)

    initial_rng = make_rng(seeds.initial_seed)
    particle_rng = make_rng(seeds.particle_seed)
    independent_rng = make_rng(seeds.independent_seed)
    covariance = identity_modal_covariance(num_modes)

    initial_particle_states = initial_rng.normal(loc=0.0, scale=0.25, size=(n_particles, num_modes))
    initial_label_states = initial_rng.normal(
        loc=0.0,
        scale=0.25,
        size=(num_replicas, num_labels, num_modes),
    )

    brownian_particle = generate_particle_brownian_increments(
        num_steps=cfg.time_grid.num_steps,
        num_particles=n_particles,
        dt=cfg.time_grid.dt,
        covariance=covariance,
        rng=particle_rng,
    )
    brownian_limit = generate_independent_replica_brownian_increments(
        num_steps=cfg.time_grid.num_steps,
        num_replicas=num_replicas,
        num_labels=num_labels,
        dt=cfg.time_grid.dt,
        covariance=covariance,
        rng=independent_rng,
    )

    stepper = ExponentialEulerStepper(linear_eigs=linear_eigs, dt=cfg.time_grid.dt)
    particle_result = simulate_particle_system_single_n(
        initial_modal_states=initial_particle_states,
        time_grid=time_grid,
        stepper=stepper,
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, cfg.interactions),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, cfg.interactions),
        brownian_increments=brownian_particle,
        seed=seeds.particle_seed,
    )

    if cfg.graph_discretization.quadrature_rule != "uniform":
        raise ValueError("Only uniform quadrature_rule is currently supported in run_trial.")

    limit_result = run_picard_limit(
        initial_modal_states=initial_label_states,
        time_grid=time_grid,
        linear_eigs=linear_eigs,
        drift_kernel_matrix=drift_kernel_labels,
        diffusion_kernel_matrix=diffusion_kernel_labels,
        drift_interaction_map=lambda x, y: g_modal(x, y, cfg.interactions),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, cfg.interactions),
        brownian_increments=brownian_limit,
        labels=alpha_labels,
        quadrature_weights=np.full((num_labels,), 1.0 / float(num_labels), dtype=float),
        max_iterations=cfg.independent_process.picard_max_iterations,
        tolerance=cfg.independent_process.picard_tolerance,
    )

    path_tests = build_default_path_test_bank(num_modes)
    fixed_tests = build_default_fixed_time_test_bank(num_modes)
    path_report = estimate_pathspace_discrepancy(
        particle_empirical_law=particle_result,
        averaged_limit_law=limit_result.averaged_law,
        tests=path_tests,
    )
    fixed_reports: list[FixedTimeTrialDiagnostics] = []
    for time in cfg.diagnostics.fixed_diagnostic_times:
        fixed_report = estimate_fixed_time_discrepancy(
            particle_empirical_law=particle_result,
            averaged_limit_law=limit_result.averaged_law,
            tests=fixed_tests,
            time=float(time),
        )
        fixed_reports.append(
            FixedTimeTrialDiagnostics(
                time=float(fixed_report.time),
                test_names=list(fixed_report.test_names),
                discrepancies=[float(value) for value in fixed_report.discrepancies.tolist()],
                max_discrepancy=float(fixed_report.max_discrepancy),
                mean_abs_discrepancy=float(fixed_report.mean_abs_discrepancy),
            )
        )

    return TrialResult(
        n_particles=n_particles,
        trial_index=trial_index,
        seeds=seeds,
        pathspace=PathspaceTrialDiagnostics(
            test_names=list(path_report.test_names),
            discrepancies=[float(value) for value in path_report.discrepancies.tolist()],
            max_discrepancy=float(path_report.max_discrepancy),
            mean_abs_discrepancy=float(path_report.mean_abs_discrepancy),
        ),
        fixed_time=fixed_reports,
        picard_converged=bool(limit_result.diagnostics.converged),
        picard_iterations=int(limit_result.diagnostics.iterations_completed),
        picard_final_delta=float(limit_result.diagnostics.final_delta),
    )


def _build_trial_seed_bundle(
    *,
    base_seed: int,
    n_particles: int,
    trial_index: int,
    particle_anchor_seed: int,
    independent_anchor_seed: int,
    initial_anchor_seed: int,
) -> TrialSeedBundle:
    """Derive deterministic but distinct seeds for one outer trial."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    seed_sequence = np.random.SeedSequence(
        [
            base_seed,
            particle_anchor_seed,
            independent_anchor_seed,
            initial_anchor_seed,
            n_particles,
            trial_index,
        ]
    )
    generated = seed_sequence.generate_state(4, dtype=np.uint64)
    return TrialSeedBundle(
        trial_seed=int(generated[0]),
        particle_seed=int(generated[1]),
        independent_seed=int(generated[2]),
        initial_seed=int(generated[3]),
    )


def _build_modal_eigenvalues(
    *,
    num_modes: int,
    nu: float,
    kappa: float,
    domain_length: float,
    boundary_condition: str,
) -> np.ndarray:
    """Build generator eigenvalues for the configured boundary condition."""
    mode_ids = np.arange(1, num_modes + 1, dtype=float)
    if boundary_condition == "dirichlet":
        wave_numbers = np.pi * mode_ids / domain_length
    elif boundary_condition == "neumann":
        wave_numbers = np.pi * (mode_ids - 1.0) / domain_length
    elif boundary_condition == "periodic":
        wave_numbers = 2.0 * np.pi * mode_ids / domain_length
    else:
        raise ValueError(f"Unsupported boundary_condition: {boundary_condition}")
    laplace_eigs = -(wave_numbers**2)
    return nu * laplace_eigs - kappa


def _build_kernel_from_config(
    *,
    family: str,
    parameters: dict[str, float],
) -> Callable[[float, float], float]:
    """Build deterministic kernels from schema-level kernel family definitions."""
    if family == "constant":
        value = float(parameters.get("value", 0.0))
        return lambda alpha, beta: value

    if family == "gaussian":
        bandwidth = float(parameters["bandwidth"])
        amplitude = float(parameters.get("amplitude", 1.0))
        offset = float(parameters.get("offset", 0.0))
        inv_two_bw_sq = 1.0 / (2.0 * bandwidth * bandwidth)
        return lambda alpha, beta: (
            offset + amplitude * np.exp(-((alpha - beta) ** 2) * inv_two_bw_sq)
        )

    if family == "polynomial":
        degree = int(parameters["degree"])
        scale = float(parameters.get("scale", 1.0))
        offset = float(parameters.get("offset", 0.0))
        return lambda alpha, beta: scale * ((offset + alpha * beta) ** degree)

    if family == "power_law":
        scale = float(parameters["scale"])
        exponent = float(parameters["exponent"])
        offset = float(parameters.get("offset", 0.0))
        return lambda alpha, beta: offset + scale / ((1.0 + abs(alpha - beta)) ** exponent)

    raise ValueError(f"Unsupported kernel family: {family}")


__all__ = [
    "FixedTimeTrialDiagnostics",
    "PathspaceTrialDiagnostics",
    "TrialResult",
    "TrialSeedBundle",
    "run_trial",
]
