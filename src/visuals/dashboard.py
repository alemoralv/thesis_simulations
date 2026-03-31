"""Thin interactive dashboard for serialized flagship simulation artifacts."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from src.config.io import load_config
from src.config.schemas import ExperimentConfig
from src.dgm.discretization import build_dgm_matrices
from src.observables.law_summary import AveragedPathLawSurrogate
from src.visuals.data_prep import (
    prepare_averaged_limit_path_cloud_embedding,
    prepare_particle_path_cloud_embedding,
)
from src.visuals.figures_static import prepare_discrepancy_vs_n_data, prepare_probability_vs_n_data


@dataclass(frozen=True)
class DashboardManifest:
    """Manifest describing which serialized artifacts the dashboard must load."""

    config_path: Path
    study_path: Path
    particle_by_n: dict[int, Path]
    limit_by_n: dict[int, Path]
    theorem_reference: str
    corollary_reference: str


@dataclass(frozen=True)
class DashboardDataBundle:
    """In-memory dashboard payload loaded from serialized files only."""

    config: ExperimentConfig
    study_payload: Mapping[str, object]
    particle_payloads: dict[int, Mapping[str, object]]
    limit_payloads: dict[int, Mapping[str, object]]
    theorem_reference: str
    corollary_reference: str


def load_dashboard_bundle(manifest_path: str | Path) -> DashboardDataBundle:
    """Load all dashboard inputs from a JSON manifest.

    Args:
        manifest_path: Path to a JSON manifest declaring serialized artifact files.

    Returns:
        DashboardDataBundle: Fully loaded in-memory payload for app construction.
    """
    manifest_file = Path(manifest_path)
    root = manifest_file.parent
    manifest_payload = _load_json_mapping(manifest_file)

    manifest = DashboardManifest(
        config_path=_resolve_path(root, str(manifest_payload["config_path"])),
        study_path=_resolve_path(root, str(manifest_payload["study_path"])),
        particle_by_n={
            int(n_key): _resolve_path(root, str(path_str))
            for n_key, path_str in _expect_mapping(manifest_payload["particle_by_n"]).items()
        },
        limit_by_n={
            int(n_key): _resolve_path(root, str(path_str))
            for n_key, path_str in _expect_mapping(manifest_payload["limit_by_n"]).items()
        },
        theorem_reference=str(
            manifest_payload.get(
                "theorem_reference",
                "Theorem (mean-field weak convergence proxy, model spec Section 7).",
            )
        ),
        corollary_reference=str(
            manifest_payload.get(
                "corollary_reference",
                "Corollary (convergence in probability across N, model spec Section 7).",
            )
        ),
    )

    config = load_config(manifest.config_path)
    study_payload = _load_json_mapping(manifest.study_path)
    particle_payloads = {n: _load_json_mapping(path) for n, path in manifest.particle_by_n.items()}
    limit_payloads = {n: _load_json_mapping(path) for n, path in manifest.limit_by_n.items()}
    shared_n = sorted(set(particle_payloads).intersection(limit_payloads))
    if not shared_n:
        raise ValueError("Manifest must provide at least one shared N in particle_by_n and limit_by_n.")

    # Reason: forcing a common N index keeps cross-view comparisons coherent.
    filtered_particle = {n: particle_payloads[n] for n in shared_n}
    filtered_limit = {n: limit_payloads[n] for n in shared_n}
    return DashboardDataBundle(
        config=config,
        study_payload=study_payload,
        particle_payloads=filtered_particle,
        limit_payloads=filtered_limit,
        theorem_reference=manifest.theorem_reference,
        corollary_reference=manifest.corollary_reference,
    )


def create_dash_app(bundle: DashboardDataBundle) -> Any:
    """Create the interactive Plotly Dash app from loaded payloads."""
    try:
        from dash import Dash, Input, Output, dcc, html
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("dash is required to run the interactive dashboard.") from exc

    n_values = sorted(bundle.particle_payloads.keys())
    initial_n = n_values[0]
    time_grid = _extract_time_grid(bundle.particle_payloads[initial_n])
    fixed_times = _extract_fixed_times(bundle.study_payload)
    epsilons = [float(value) for value in bundle.study_payload.get("epsilons", [0.1])]
    if not epsilons:
        epsilons = [0.1]

    app = Dash(__name__)
    app.layout = html.Div(
        [
            html.H2("Flagship Simulation Dashboard"),
            html.P(
                "Serialized-artifact viewer only (no live experiment execution).",
                style={"fontStyle": "italic"},
            ),
            html.Div(
                [
                    html.Label("Particle count N"),
                    dcc.Dropdown(
                        id="n-select",
                        options=[{"label": str(n), "value": n} for n in n_values],
                        value=initial_n,
                        clearable=False,
                    ),
                    html.Label("Time t"),
                    dcc.Slider(
                        id="t-select",
                        min=0,
                        max=len(time_grid) - 1,
                        step=1,
                        value=len(time_grid) // 2,
                        marks={idx: f"{time_grid[idx]:.2f}" for idx in _slider_mark_indices(len(time_grid))},
                    ),
                    html.Label("Path cloud view"),
                    dcc.RadioItems(
                        id="view-select",
                        options=[
                            {"label": "Particle empirical cloud", "value": "particle"},
                            {"label": "Averaged limit cloud", "value": "limit"},
                        ],
                        value="particle",
                        inline=True,
                    ),
                    html.Label("Epsilon for probability curve"),
                    dcc.Dropdown(
                        id="epsilon-select",
                        options=[{"label": f"{eps:g}", "value": eps} for eps in epsilons],
                        value=epsilons[0],
                        clearable=False,
                    ),
                ],
                style={"display": "grid", "gridTemplateColumns": "1fr", "gap": "0.4rem"},
            ),
            html.Hr(),
            html.H4("DGM kernels and finite-N discretizations"),
            html.P(
                f"Linked to {bundle.theorem_reference}",
                style={"marginBottom": "0.25rem"},
            ),
            dcc.Graph(id="fig-kernels"),
            html.H4("Path-cloud embeddings"),
            html.P(
                f"Linked to {bundle.theorem_reference}",
                style={"marginBottom": "0.25rem"},
            ),
            dcc.Graph(id="fig-path-embedding"),
            html.H4("Fixed-time empirical laws"),
            html.P(
                f"Linked to {bundle.theorem_reference}",
                style={"marginBottom": "0.25rem"},
            ),
            dcc.Graph(id="fig-fixed-time-law"),
            html.H4("Convergence curves"),
            html.P(
                f"Linked to {bundle.corollary_reference}",
                style={"marginBottom": "0.25rem"},
            ),
            dcc.Graph(id="fig-discrepancy"),
            dcc.Graph(id="fig-probability"),
            dcc.Store(id="fixed-times-store", data=fixed_times),
        ],
        style={"maxWidth": "1200px", "margin": "0 auto", "padding": "1rem"},
    )

    @app.callback(
        Output("fig-kernels", "figure"),
        Output("fig-path-embedding", "figure"),
        Output("fig-fixed-time-law", "figure"),
        Output("fig-discrepancy", "figure"),
        Output("fig-probability", "figure"),
        Input("n-select", "value"),
        Input("t-select", "value"),
        Input("view-select", "value"),
        Input("epsilon-select", "value"),
        Input("fixed-times-store", "data"),
    )
    def _update_figures(
        n_particles: int,
        t_index: int,
        view_kind: str,
        epsilon: float,
        fixed_times_data: list[float],
    ) -> tuple[Any, Any, Any, Any, Any]:
        selected_n = int(n_particles)
        t_idx = int(t_index)
        fig_kernels = _build_dgm_figure(bundle, selected_n)
        fig_path = _build_path_embedding_figure(bundle, selected_n, view_kind)
        fig_law = _build_fixed_time_law_figure(bundle, selected_n, t_idx)
        selected_fixed_time = _nearest_value(
            np.asarray(fixed_times_data, dtype=float),
            _extract_time_grid(bundle.particle_payloads[selected_n])[t_idx],
        )
        fig_disc = _build_discrepancy_curve_figure(bundle, float(selected_fixed_time))
        fig_prob = _build_probability_curve_figure(
            bundle,
            epsilon=float(epsilon),
            fixed_time=float(selected_fixed_time),
        )
        return fig_kernels, fig_path, fig_law, fig_disc, fig_prob

    return app


def _build_dgm_figure(bundle: DashboardDataBundle, n_particles: int) -> Any:
    """Build a 2x2 DGM panel: continuum kernels and finite-N matrices."""
    go, make_subplots = _require_plotly()
    w_kernel = _kernel_from_config(
        family=bundle.config.kernels.drift_family,
        parameters=bundle.config.kernels.drift_parameters,
    )
    what_kernel = _kernel_from_config(
        family=bundle.config.kernels.diffusion_family,
        parameters=bundle.config.kernels.diffusion_parameters,
    )
    dense = np.linspace(0.0, 1.0, 120, dtype=float)
    w_values = np.array([[w_kernel(alpha, beta) for beta in dense] for alpha in dense], dtype=float)
    what_values = np.array(
        [[what_kernel(alpha, beta) for beta in dense] for alpha in dense],
        dtype=float,
    )
    adjacency_w, adjacency_what = build_dgm_matrices(
        w_kernel=w_kernel,
        what_kernel=what_kernel,
        n=int(n_particles),
    )

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("W(alpha,beta)", "A^N", "What(alpha,beta)", "Ahat^N"),
    )
    fig.add_trace(go.Heatmap(z=w_values, colorscale="Viridis", showscale=False), row=1, col=1)
    fig.add_trace(go.Heatmap(z=adjacency_w, colorscale="Viridis", showscale=False), row=1, col=2)
    fig.add_trace(go.Heatmap(z=what_values, colorscale="Viridis", showscale=False), row=2, col=1)
    fig.add_trace(go.Heatmap(z=adjacency_what, colorscale="Viridis", showscale=False), row=2, col=2)
    fig.update_layout(title=f"DGM kernels and discretizations (N={n_particles})", height=700)
    return fig


def _build_path_embedding_figure(bundle: DashboardDataBundle, n_particles: int, view_kind: str) -> Any:
    """Build path-cloud PCA view for selected N and source kind."""
    go, _ = _require_plotly()
    if view_kind == "particle":
        particle_result = _coerce_particle_result(bundle.particle_payloads[n_particles])
        _, embedding = prepare_particle_path_cloud_embedding(
            particle_result,
            n_components=2,
            mode_indices=(0, 1),
            sample_times=_default_sample_times(particle_result.time_grid),
        )
        title = f"Particle path-cloud embedding (N={n_particles})"
    else:
        limit_law = _coerce_averaged_limit(bundle.limit_payloads[n_particles])
        _, embedding = prepare_averaged_limit_path_cloud_embedding(
            limit_law,
            n_components=2,
            mode_indices=(0, 1),
            sample_times=_default_sample_times(limit_law.time_grid),
        )
        title = f"Averaged-limit path-cloud embedding (N={n_particles})"

    points = embedding.projected_values
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=points[:, 0],
            y=points[:, 1],
            mode="markers",
            marker={"size": 6, "opacity": 0.65},
            name=view_kind,
        )
    )
    fig.update_layout(title=title, xaxis_title="PC1", yaxis_title="PC2")
    return fig


def _build_fixed_time_law_figure(bundle: DashboardDataBundle, n_particles: int, t_index: int) -> Any:
    """Build fixed-time empirical-law comparison histogram on mode 0."""
    go, _ = _require_plotly()
    particle_payload = bundle.particle_payloads[n_particles]
    limit_payload = bundle.limit_payloads[n_particles]
    particle_paths = np.asarray(particle_payload["modal_paths"], dtype=float)
    limit_paths = np.asarray(limit_payload["modal_paths"], dtype=float)
    idx = int(np.clip(t_index, 0, particle_paths.shape[0] - 1))
    particle_samples = particle_paths[idx, :, 0]
    limit_samples = limit_paths[:, idx, 0]
    time_value = float(_extract_time_grid(particle_payload)[idx])

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=particle_samples,
            name="particle (mode 0)",
            opacity=0.6,
            histnorm="probability density",
            nbinsx=40,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=limit_samples,
            name="averaged limit (mode 0)",
            opacity=0.6,
            histnorm="probability density",
            nbinsx=40,
        )
    )
    fig.update_layout(
        barmode="overlay",
        title=f"Fixed-time empirical laws at t={time_value:.3f} (mode 0)",
        xaxis_title="modal coordinate",
        yaxis_title="density",
    )
    return fig


def _build_discrepancy_curve_figure(bundle: DashboardDataBundle, fixed_time: float) -> Any:
    """Build discrepancy-vs-N curves for path-space and fixed-time proxies."""
    go, _ = _require_plotly()
    path_data = prepare_discrepancy_vs_n_data(bundle.study_payload, metric="pathspace")
    fixed_data = prepare_discrepancy_vs_n_data(
        bundle.study_payload,
        metric="fixed_time",
        fixed_time=fixed_time,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=path_data.n_values,
            y=path_data.central,
            mode="lines+markers",
            name="path-space mean",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fixed_data.n_values,
            y=fixed_data.central,
            mode="lines+markers",
            name=f"fixed-time mean (t={fixed_time:g})",
        )
    )
    fig.update_layout(title="Discrepancy vs N", xaxis_title="N", yaxis_title="discrepancy")
    return fig


def _build_probability_curve_figure(
    bundle: DashboardDataBundle,
    *,
    epsilon: float,
    fixed_time: float,
) -> Any:
    """Build exceedance-probability-vs-N curves for path and fixed-time errors."""
    go, _ = _require_plotly()
    path_curve = prepare_probability_vs_n_data(
        bundle.study_payload,
        epsilon=epsilon,
        source="pathspace",
    )
    fixed_curve = prepare_probability_vs_n_data(
        bundle.study_payload,
        epsilon=epsilon,
        source="fixed_time",
        fixed_time=fixed_time,
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=path_curve.n_values,
            y=path_curve.probabilities,
            mode="lines+markers",
            name="path-space",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fixed_curve.n_values,
            y=fixed_curve.probabilities,
            mode="lines+markers",
            name=f"fixed-time (t={fixed_time:g})",
        )
    )
    fig.update_layout(
        title=f"Exceedance probability vs N (epsilon={epsilon:g})",
        xaxis_title="N",
        yaxis_title="P(error > epsilon)",
        yaxis={"range": [-0.02, 1.02]},
    )
    return fig


def _coerce_particle_result(payload: Mapping[str, object]) -> Any:
    """Create a ParticleSystemSimulationResult-like object from serialized mapping."""
    from src.dynamics.particle_system import ParticleSystemMetadata, ParticleSystemSimulationResult

    modal_paths = np.asarray(payload["modal_paths"], dtype=float)
    time_grid = np.asarray(payload["time_grid"], dtype=float)
    metadata_dict = payload.get("metadata", {})
    if not isinstance(metadata_dict, Mapping):
        metadata_dict = {}
    metadata = ParticleSystemMetadata(
        num_particles=int(metadata_dict.get("num_particles", modal_paths.shape[1])),
        num_modes=int(metadata_dict.get("num_modes", modal_paths.shape[2])),
        num_steps=int(metadata_dict.get("num_steps", modal_paths.shape[0] - 1)),
        dt=float(metadata_dict.get("dt", time_grid[1] - time_grid[0])),
        seed=int(metadata_dict["seed"]) if metadata_dict.get("seed") is not None else None,
        drift_scale=float(
            metadata_dict.get("drift_scale", 1.0 / max(modal_paths.shape[1], 1))
        ),
        diffusion_scale=float(
            metadata_dict.get("diffusion_scale", 1.0 / max(modal_paths.shape[1], 1))
        ),
    )
    return ParticleSystemSimulationResult(
        time_grid=time_grid,
        modal_paths=modal_paths,
        field_paths=None,
        field_time_indices=None,
        metadata=metadata,
    )


def _coerce_averaged_limit(payload: Mapping[str, object]) -> AveragedPathLawSurrogate:
    """Create an AveragedPathLawSurrogate from serialized mapping."""
    modal_paths = np.asarray(payload["modal_paths"], dtype=float)
    time_grid = np.asarray(payload["time_grid"], dtype=float)
    source_num_labels = int(payload.get("source_num_labels", 1))
    return AveragedPathLawSurrogate(
        time_grid=time_grid,
        modal_paths=modal_paths,
        source_num_labels=source_num_labels,
    )


def _load_json_mapping(path: Path) -> Mapping[str, object]:
    """Load one JSON payload file into a mapping."""
    parsed = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(parsed, Mapping):
        raise ValueError(f"Expected mapping JSON at {path}, got {type(parsed).__name__}.")
    return parsed


def _resolve_path(root: Path, maybe_relative: str) -> Path:
    """Resolve manifest path entries relative to the manifest directory."""
    path = Path(maybe_relative)
    if path.is_absolute():
        return path
    return (root / path).resolve()


def _extract_time_grid(payload: Mapping[str, object]) -> np.ndarray:
    """Extract and validate serialized time grid."""
    grid = np.asarray(payload["time_grid"], dtype=float)
    if grid.ndim != 1 or grid.shape[0] < 2:
        raise ValueError(
            "Serialized payload time_grid must be one-dimensional with length >= 2."
        )
    return grid


def _extract_fixed_times(study_payload: Mapping[str, object]) -> list[float]:
    """Extract available fixed diagnostic times from serialized study outputs."""
    by_n = study_payload.get("by_n")
    if not isinstance(by_n, list) or not by_n:
        return [0.0]
    first = by_n[0]
    if not isinstance(first, Mapping):
        return [0.0]
    fixed_samples = first.get("fixed_time_samples")
    if not isinstance(fixed_samples, Mapping):
        return [0.0]
    return sorted(float(key) for key in fixed_samples.keys())


def _nearest_value(values: np.ndarray, target: float) -> float:
    """Return nearest value in one-dimensional float array."""
    if values.size == 0:
        return target
    idx = int(np.argmin(np.abs(values - target)))
    return float(values[idx])


def _expect_mapping(value: object) -> Mapping[str, object]:
    """Validate value is a mapping."""
    if not isinstance(value, Mapping):
        raise ValueError("Expected mapping value in dashboard manifest.")
    return value


def _default_sample_times(time_grid: np.ndarray) -> tuple[float, ...]:
    """Pick sparse representative times for path cloud feature extraction."""
    indices = _slider_mark_indices(time_grid.shape[0])
    return tuple(float(time_grid[idx]) for idx in indices)


def _slider_mark_indices(length: int) -> tuple[int, ...]:
    """Create stable sparse slider marks for large time grids."""
    if length <= 5:
        return tuple(range(length))
    return (0, length // 4, length // 2, (3 * length) // 4, length - 1)


def _kernel_from_config(
    *,
    family: str,
    parameters: Mapping[str, float],
) -> Any:
    """Build kernel callable from config-level family definitions."""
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
    raise ValueError(f"Unsupported kernel family for dashboard: {family}")


def _require_plotly() -> tuple[Any, Any]:
    """Import Plotly lazily with a clear optional dependency error."""
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("plotly is required to build dashboard figures.") from exc
    return go, make_subplots


__all__ = [
    "DashboardDataBundle",
    "DashboardManifest",
    "create_dash_app",
    "load_dashboard_bundle",
]
