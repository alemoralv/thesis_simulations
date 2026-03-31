"""End-to-end artifact generation for visualization workflows."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from src.config.defaults import get_default_config
from src.config.io import save_config
from src.config.schemas import ExperimentConfig
from src.dgm.discretization import build_label_grid, discretize_kernel
from src.dynamics.interactions import g_modal, h_modal
from src.dynamics.noise import (
    generate_independent_replica_brownian_increments,
    generate_particle_brownian_increments,
    identity_modal_covariance,
)
from src.dynamics.particle_system import ParticleSystemSimulationResult, simulate_particle_system_single_n
from src.experiments.run_convergence_study import ConvergenceStudyResult, run_convergence_study
from src.solvers.exponential_euler import ExponentialEulerStepper
from src.solvers.picard_limit import PicardLimitResult, run_picard_limit
from src.solvers.time_grid import build_time_grid
from src.utils.randomness import make_rng
from src.visuals.figures_static import (
    FigureExportOptions,
    export_figure,
    plot_dgm_kernel_and_adjacency,
    plot_discrepancy_vs_n_curve,
    plot_probability_vs_n_curve,
    prepare_dgm_kernel_figure_data,
    prepare_discrepancy_vs_n_data,
    prepare_probability_vs_n_data,
)


@dataclass(frozen=True)
class VisualizationArtifactPaths:
    """Paths for generated visualization artifacts."""

    config_path: Path
    study_path: Path
    manifest_path: Path
    particle_paths_by_n: dict[int, Path]
    limit_paths_by_n: dict[int, Path]
    static_figure_paths: list[Path]


def generate_visualization_artifacts(
    *,
    cfg: ExperimentConfig | None = None,
    output_dir: str | Path | None = None,
    n_list: Sequence[int] | None = None,
    epsilons: Sequence[float] | None = None,
    base_seed: int | None = None,
    trial_index_for_snapshots: int = 0,
    generate_static_figures: bool = True,
) -> VisualizationArtifactPaths:
    """Generate all artifacts needed for static figures and dashboard.

    Args:
        cfg: Optional pre-built experiment config. Defaults to baseline config.
        output_dir: Output directory for generated JSON/figure artifacts.
        n_list: Optional particle sizes for study and snapshot payloads.
        epsilons: Optional epsilon values for probability curves.
        base_seed: Optional deterministic seed anchor.
        trial_index_for_snapshots: Trial index used for per-N payload snapshots.
        generate_static_figures: Whether to render static PNG outputs.

    Returns:
        VisualizationArtifactPaths: Paths to generated files.
    """
    if trial_index_for_snapshots < 0:
        raise ValueError("trial_index_for_snapshots must be non-negative.")

    config = (cfg or get_default_config()).model_copy(deep=True)
    resolved_n = _resolve_n_values(config=config, n_list=n_list)
    resolved_eps = _resolve_epsilons(epsilons=epsilons)
    root_dir = _resolve_output_dir(config=config, output_dir=output_dir)
    artifacts_dir = root_dir / "artifacts"
    root_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    config_path = root_dir / "config_flagship.json"
    save_config(config, config_path)

    study = run_convergence_study(
        cfg=config,
        epsilons=resolved_eps,
        n_list=resolved_n,
        base_seed=base_seed,
    )
    study_path = root_dir / "convergence_study.json"
    _write_json(path=study_path, payload=study.as_dict())

    particle_paths_by_n: dict[int, Path] = {}
    limit_paths_by_n: dict[int, Path] = {}
    for n_particles in resolved_n:
        particle_result, limit_result = _simulate_payload_pair_for_n(
            config=config,
            n_particles=n_particles,
            trial_index=trial_index_for_snapshots,
            base_seed=base_seed,
        )
        particle_path = root_dir / f"particle_n{n_particles}.json"
        limit_path = root_dir / f"limit_n{n_particles}.json"
        _write_json(path=particle_path, payload=_particle_result_payload(particle_result))
        _write_json(path=limit_path, payload=_limit_result_payload(limit_result))
        particle_paths_by_n[n_particles] = particle_path
        limit_paths_by_n[n_particles] = limit_path

    manifest_path = root_dir / "dashboard_manifest.json"
    manifest_payload = {
        "config_path": str(config_path.name),
        "study_path": str(study_path.name),
        "particle_by_n": {str(n): str(path.name) for n, path in particle_paths_by_n.items()},
        "limit_by_n": {str(n): str(path.name) for n, path in limit_paths_by_n.items()},
        "theorem_reference": "Theorem (mean-field weak convergence proxy, model spec Section 7).",
        "corollary_reference": "Corollary (convergence in probability across N, model spec Section 7).",
    }
    _write_json(path=manifest_path, payload=manifest_payload)

    static_paths: list[Path] = []
    if generate_static_figures:
        static_paths = _render_static_figures(
            config=config,
            study=study,
            selected_n=resolved_n,
            epsilons=resolved_eps,
            output_dir=artifacts_dir,
        )

    return VisualizationArtifactPaths(
        config_path=config_path,
        study_path=study_path,
        manifest_path=manifest_path,
        particle_paths_by_n=particle_paths_by_n,
        limit_paths_by_n=limit_paths_by_n,
        static_figure_paths=static_paths,
    )


def _render_static_figures(
    *,
    config: ExperimentConfig,
    study: ConvergenceStudyResult,
    selected_n: Sequence[int],
    epsilons: Sequence[float],
    output_dir: Path,
) -> list[Path]:
    """Render a minimal static figure set from generated study outputs."""
    saved_paths: list[Path] = []
    w_kernel = _kernel_from_config(
        family=config.kernels.drift_family,
        parameters=config.kernels.drift_parameters,
    )
    what_kernel = _kernel_from_config(
        family=config.kernels.diffusion_family,
        parameters=config.kernels.diffusion_parameters,
    )
    dgm_data = prepare_dgm_kernel_figure_data(
        w_kernel=w_kernel,
        what_kernel=what_kernel,
        selected_n=selected_n,
        kernel_grid_size=120,
    )
    fig_dgm = plot_dgm_kernel_and_adjacency(dgm_data)
    saved_paths.extend(
        export_figure(
            fig_dgm,
            FigureExportOptions(output_dir=output_dir, file_stem="dgm_kernels_and_matrices"),
        )
    )

    fig_disc = plot_discrepancy_vs_n_curve(prepare_discrepancy_vs_n_data(study, metric="pathspace"))
    saved_paths.extend(
        export_figure(
            fig_disc,
            FigureExportOptions(output_dir=output_dir, file_stem="discrepancy_vs_n_pathspace"),
        )
    )

    fig_prob = plot_probability_vs_n_curve(
        prepare_probability_vs_n_data(study, epsilon=float(epsilons[0]), source="pathspace")
    )
    saved_paths.extend(
        export_figure(
            fig_prob,
            FigureExportOptions(
                output_dir=output_dir,
                file_stem=f"probability_vs_n_eps_{str(epsilons[0]).replace('.', 'p')}",
            ),
        )
    )
    return saved_paths


def _simulate_payload_pair_for_n(
    *,
    config: ExperimentConfig,
    n_particles: int,
    trial_index: int,
    base_seed: int | None,
) -> tuple[ParticleSystemSimulationResult, PicardLimitResult]:
    """Simulate particle and averaged-limit payloads for one N."""
    if n_particles <= 0:
        raise ValueError("n_particles must be positive.")

    seed_bundle = _build_seed_bundle(
        base_seed=int(base_seed if base_seed is not None else config.random_seeds.get("global", 0)),
        n_particles=n_particles,
        trial_index=trial_index,
        particle_anchor_seed=config.random_seeds.get("particle_system", 0),
        independent_anchor_seed=config.random_seeds.get("independent_process", 0),
        initial_anchor_seed=config.random_seeds.get("global", 0),
    )
    num_modes = config.basis.K
    num_labels = config.graph_discretization.label_grid_size_M
    num_replicas = config.particle_system.number_of_replicas_R
    if config.graph_discretization.quadrature_rule != "uniform":
        raise ValueError("Only uniform quadrature_rule is supported by visualization artifacts.")

    time_grid = build_time_grid(
        T=config.time_grid.T,
        dt=config.time_grid.dt,
        num_steps=config.time_grid.num_steps,
    )
    linear_eigs = _build_modal_eigenvalues(
        num_modes=num_modes,
        nu=config.generator.nu,
        kappa=config.generator.kappa,
        domain_length=config.basis.domain_length,
        boundary_condition=config.basis.boundary_condition,
    )
    drift_kernel = _kernel_from_config(
        family=config.kernels.drift_family,
        parameters=config.kernels.drift_parameters,
    )
    diffusion_kernel = _kernel_from_config(
        family=config.kernels.diffusion_family,
        parameters=config.kernels.diffusion_parameters,
    )

    alpha_particles = build_label_grid(n_particles, convention="midpoint")
    alpha_labels = build_label_grid(num_labels, convention="midpoint")
    adjacency = discretize_kernel(drift_kernel, alpha_particles, alpha_particles)
    adjacency_hat = discretize_kernel(diffusion_kernel, alpha_particles, alpha_particles)
    drift_kernel_labels = discretize_kernel(drift_kernel, alpha_labels, alpha_labels)
    diffusion_kernel_labels = discretize_kernel(diffusion_kernel, alpha_labels, alpha_labels)

    initial_rng = make_rng(seed_bundle["initial_seed"])
    particle_rng = make_rng(seed_bundle["particle_seed"])
    independent_rng = make_rng(seed_bundle["independent_seed"])
    covariance = identity_modal_covariance(num_modes)

    initial_particle_states = initial_rng.normal(loc=0.0, scale=0.25, size=(n_particles, num_modes))
    initial_label_states = initial_rng.normal(
        loc=0.0,
        scale=0.25,
        size=(num_replicas, num_labels, num_modes),
    )

    brownian_particle = generate_particle_brownian_increments(
        num_steps=config.time_grid.num_steps,
        num_particles=n_particles,
        dt=config.time_grid.dt,
        covariance=covariance,
        rng=particle_rng,
    )
    brownian_limit = generate_independent_replica_brownian_increments(
        num_steps=config.time_grid.num_steps,
        num_replicas=num_replicas,
        num_labels=num_labels,
        dt=config.time_grid.dt,
        covariance=covariance,
        rng=independent_rng,
    )

    stepper = ExponentialEulerStepper(linear_eigs=linear_eigs, dt=config.time_grid.dt)
    particle_result = simulate_particle_system_single_n(
        initial_modal_states=initial_particle_states,
        time_grid=time_grid,
        stepper=stepper,
        adjacency=adjacency,
        adjacency_hat=adjacency_hat,
        drift_interaction_map=lambda x, y: g_modal(x, y, config.interactions),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, config.interactions),
        brownian_increments=brownian_particle,
        seed=seed_bundle["particle_seed"],
    )
    limit_result = run_picard_limit(
        initial_modal_states=initial_label_states,
        time_grid=time_grid,
        linear_eigs=linear_eigs,
        drift_kernel_matrix=drift_kernel_labels,
        diffusion_kernel_matrix=diffusion_kernel_labels,
        drift_interaction_map=lambda x, y: g_modal(x, y, config.interactions),
        diffusion_interaction_map=lambda x, y: h_modal(x, y, config.interactions),
        brownian_increments=brownian_limit,
        labels=alpha_labels,
        quadrature_weights=np.full((num_labels,), 1.0 / float(num_labels), dtype=float),
        max_iterations=config.independent_process.picard_max_iterations,
        tolerance=config.independent_process.picard_tolerance,
    )
    return particle_result, limit_result


def _particle_result_payload(result: ParticleSystemSimulationResult) -> Mapping[str, object]:
    """Convert particle simulation result to dashboard-compatible payload."""
    return {
        "time_grid": result.time_grid.tolist(),
        "modal_paths": result.modal_paths.tolist(),
        "metadata": {
            "num_particles": result.metadata.num_particles,
            "num_modes": result.metadata.num_modes,
            "num_steps": result.metadata.num_steps,
            "dt": result.metadata.dt,
            "seed": result.metadata.seed,
            "drift_scale": result.metadata.drift_scale,
            "diffusion_scale": result.metadata.diffusion_scale,
        },
    }


def _limit_result_payload(result: PicardLimitResult) -> Mapping[str, object]:
    """Convert averaged limit result to dashboard-compatible payload."""
    return {
        "time_grid": result.averaged_law.time_grid.tolist(),
        "modal_paths": result.averaged_law.modal_paths.tolist(),
        "source_num_labels": int(result.averaged_law.source_num_labels),
    }


def _resolve_output_dir(*, config: ExperimentConfig, output_dir: str | Path | None) -> Path:
    """Resolve output root path for visualization artifacts."""
    if output_dir is not None:
        return Path(output_dir).resolve()
    return Path(config.diagnostics.output_directory).resolve()


def _resolve_n_values(*, config: ExperimentConfig, n_list: Sequence[int] | None) -> list[int]:
    """Resolve and validate particle sizes used for visualization artifacts."""
    values = list(config.particle_system.N_list if n_list is None else n_list)
    if len(values) == 0:
        raise ValueError("n_list must be non-empty.")
    checked = sorted({int(value) for value in values})
    if checked != values and n_list is not None:
        raise ValueError("n_list must be strictly increasing with unique values.")
    if any(value <= 0 for value in checked):
        raise ValueError("n_list entries must be positive.")
    return checked


def _resolve_epsilons(*, epsilons: Sequence[float] | None) -> list[float]:
    """Resolve and validate probability-threshold epsilons."""
    default_eps = [0.15, 0.25, 0.35]
    values = default_eps if epsilons is None else [float(value) for value in epsilons]
    if len(values) == 0:
        raise ValueError("epsilons must be non-empty.")
    if any(value < 0.0 for value in values):
        raise ValueError("epsilons must be non-negative.")
    return sorted(set(values))


def _write_json(*, path: Path, payload: Mapping[str, object]) -> None:
    """Write JSON mapping payload to disk with stable formatting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _build_seed_bundle(
    *,
    base_seed: int,
    n_particles: int,
    trial_index: int,
    particle_anchor_seed: int,
    independent_anchor_seed: int,
    initial_anchor_seed: int,
) -> Mapping[str, int]:
    """Build deterministic distinct seeds for one visualization snapshot."""
    if base_seed < 0:
        raise ValueError("base_seed must be non-negative.")
    generated = np.random.SeedSequence(
        [
            base_seed,
            particle_anchor_seed,
            independent_anchor_seed,
            initial_anchor_seed,
            n_particles,
            trial_index,
        ]
    ).generate_state(4, dtype=np.uint64)
    return {
        "trial_seed": int(generated[0]),
        "particle_seed": int(generated[1]),
        "independent_seed": int(generated[2]),
        "initial_seed": int(generated[3]),
    }


def _build_modal_eigenvalues(
    *,
    num_modes: int,
    nu: float,
    kappa: float,
    domain_length: float,
    boundary_condition: str,
) -> np.ndarray:
    """Build modal eigenvalues for the configured boundary condition."""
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


def _kernel_from_config(
    *,
    family: str,
    parameters: Mapping[str, float],
) -> Callable[[float, float], float]:
    """Build deterministic kernel callable from family and parameters."""
    if family == "constant":
        value = float(parameters.get("value", 0.0))
        return lambda alpha, beta: value
    if family == "gaussian":
        bandwidth = float(parameters["bandwidth"])
        amplitude = float(parameters.get("amplitude", 1.0))
        offset = float(parameters.get("offset", 0.0))
        inv_two_bw_sq = 1.0 / (2.0 * bandwidth * bandwidth)
        return lambda alpha, beta: offset + amplitude * np.exp(-((alpha - beta) ** 2) * inv_two_bw_sq)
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


def _parse_float_csv(raw: str) -> list[float]:
    """Parse comma-separated floats from CLI argument value."""
    return [float(part.strip()) for part in raw.split(",") if part.strip()]


def _parse_int_csv(raw: str) -> list[int]:
    """Parse comma-separated integers from CLI argument value."""
    return [int(part.strip()) for part in raw.split(",") if part.strip()]


def main() -> None:
    """CLI entry point for end-to-end visualization artifact generation."""
    parser = argparse.ArgumentParser(description="Generate flagship visualization artifacts.")
    parser.add_argument("--output-dir", type=str, default=None, help="Output directory for artifacts.")
    parser.add_argument(
        "--n-list",
        type=str,
        default=None,
        help="Optional comma-separated N values (e.g. 24,48).",
    )
    parser.add_argument(
        "--epsilons",
        type=str,
        default=None,
        help="Optional comma-separated epsilon values (e.g. 0.15,0.25).",
    )
    parser.add_argument(
        "--base-seed",
        type=int,
        default=None,
        help="Optional deterministic seed anchor.",
    )
    parser.add_argument(
        "--trial-index",
        type=int,
        default=0,
        help="Trial index used when exporting per-N particle/limit snapshots.",
    )
    parser.add_argument(
        "--no-static",
        action="store_true",
        help="Skip static-figure rendering and only generate JSON payloads.",
    )
    args = parser.parse_args()

    result = generate_visualization_artifacts(
        output_dir=args.output_dir,
        n_list=_parse_int_csv(args.n_list) if args.n_list is not None else None,
        epsilons=_parse_float_csv(args.epsilons) if args.epsilons is not None else None,
        base_seed=args.base_seed,
        trial_index_for_snapshots=args.trial_index,
        generate_static_figures=not args.no_static,
    )
    print(f"Config: {result.config_path}")
    print(f"Study: {result.study_path}")
    print(f"Manifest: {result.manifest_path}")
    print("Particle payloads:")
    for n_value, path in sorted(result.particle_paths_by_n.items()):
        print(f"  N={n_value}: {path}")
    print("Limit payloads:")
    for n_value, path in sorted(result.limit_paths_by_n.items()):
        print(f"  N={n_value}: {path}")
    if result.static_figure_paths:
        print("Static figures:")
        for path in result.static_figure_paths:
            print(f"  {path}")


if __name__ == "__main__":
    main()

