"""Publication-quality static figure generation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Sequence

import numpy as np

from src.dgm.discretization import SamplingConvention, build_dgm_matrices
from src.experiments.run_convergence_study import ConvergenceStudyResult
from src.visuals.data_prep import CloudFeatureData
from src.visuals.embeddings import PCAEmbeddingResult

PathLike = str | Path


@dataclass(frozen=True)
class FigureStyle:
    """Visual style controls shared across static plots.

    Args:
        figure_size: Figure size in inches.
        dpi: Figure resolution.
        cmap: Continuous colormap name.
        point_alpha: Scatter-point alpha value.
        line_alpha: Line alpha value.
        line_width: Default line width.
        grid_alpha: Grid alpha value.
    """

    figure_size: tuple[float, float] = (11.0, 6.0)
    dpi: int = 220
    cmap: str = "viridis"
    point_alpha: float = 0.75
    line_alpha: float = 0.9
    line_width: float = 1.8
    grid_alpha: float = 0.25


@dataclass(frozen=True)
class FigureExportOptions:
    """Figure export options.

    Args:
        output_dir: Destination directory for artifacts.
        file_stem: Artifact base filename.
        formats: File formats to export.
        transparent: Whether to use transparent background.
        bbox_inches: Bounding-box mode used for savefig.
    """

    output_dir: PathLike
    file_stem: str
    formats: tuple[str, ...] = ("png",)
    transparent: bool = False
    bbox_inches: str = "tight"


@dataclass(frozen=True)
class DGMKernelFigureData:
    """Prepared data for DGM kernel and adjacency heatmaps."""

    alpha_grid: np.ndarray
    beta_grid: np.ndarray
    w_values: np.ndarray
    what_values: np.ndarray
    adjacency_by_n: dict[int, tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class ModalFieldFigureData:
    """Prepared trajectories and field profiles for static plotting."""

    time_grid: np.ndarray
    modal_trajectories: np.ndarray
    trajectory_labels: tuple[str, ...]
    field_profiles: np.ndarray
    field_times: np.ndarray
    field_x_grid: np.ndarray


@dataclass(frozen=True)
class CloudComparisonFigureData:
    """Prepared two-cloud comparison dataset."""

    cloud_a: np.ndarray
    cloud_b: np.ndarray
    label_a: str
    label_b: str
    x_label: str
    y_label: str


@dataclass(frozen=True)
class DiscrepancyCurveData:
    """Prepared discrepancy-vs-N curve with uncertainty ribbon."""

    n_values: np.ndarray
    central: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    y_label: str
    title: str


@dataclass(frozen=True)
class ProbabilityCurveData:
    """Prepared probability-vs-N curve for fixed epsilon."""

    n_values: np.ndarray
    probabilities: np.ndarray
    epsilon: float
    title: str


def prepare_dgm_kernel_figure_data(
    *,
    w_kernel: Callable[[float, float], float],
    what_kernel: Callable[[float, float], float],
    selected_n: Sequence[int],
    kernel_grid_size: int = 200,
    convention: SamplingConvention = "midpoint",
    apply_uniform_weight: bool = False,
) -> DGMKernelFigureData:
    """Prepare continuum and finite-N DGM heatmap inputs.

    Args:
        w_kernel: Drift kernel ``W(alpha, beta)``.
        what_kernel: Diffusion kernel ``What(alpha, beta)``.
        selected_n: Finite matrix sizes used for approximants.
        kernel_grid_size: Dense grid size for continuum heatmaps.
        convention: Label sampling convention for discretization.
        apply_uniform_weight: Include optional 1/N scaling in matrix entries.

    Returns:
        DGMKernelFigureData: Ready-to-plot kernel and matrix arrays.
    """
    if kernel_grid_size <= 1:
        raise ValueError("kernel_grid_size must be >= 2.")
    checked_n = _validate_n_values(selected_n)
    alpha = np.linspace(0.0, 1.0, num=kernel_grid_size, dtype=float)
    beta = np.linspace(0.0, 1.0, num=kernel_grid_size, dtype=float)
    w_values = np.array([[w_kernel(a, b) for b in beta] for a in alpha], dtype=float)
    what_values = np.array([[what_kernel(a, b) for b in beta] for a in alpha], dtype=float)

    adjacency: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for n in checked_n:
        adjacency[n] = build_dgm_matrices(
            w_kernel=w_kernel,
            what_kernel=what_kernel,
            n=n,
            convention=convention,
            apply_uniform_weight=apply_uniform_weight,
        )
    return DGMKernelFigureData(
        alpha_grid=alpha,
        beta_grid=beta,
        w_values=w_values,
        what_values=what_values,
        adjacency_by_n=adjacency,
    )


def prepare_modal_field_figure_data(
    source: Mapping[str, object] | Any,
    *,
    particle_indices: Sequence[int] = (0, 1, 2),
    mode_indices: Sequence[int] = (0, 1),
    field_sample_indices: Sequence[int] | None = None,
    field_x_grid: np.ndarray | None = None,
    field_reconstructor: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> ModalFieldFigureData:
    """Prepare representative modal trajectories and reconstructed field slices.

    Args:
        source: Result object or serialized mapping with ``time_grid`` and ``modal_paths``.
        particle_indices: Particle indices to plot as representative trajectories.
        mode_indices: Modal coordinates to display.
        field_sample_indices: Optional time indices used for field snapshots.
        field_x_grid: Spatial grid used when field reconstruction is needed.
        field_reconstructor: Callable for reconstructing fields from modal states.

    Returns:
        ModalFieldFigureData: Plot-ready trajectory and field arrays.
    """
    payload = _coerce_mapping(source)
    time_grid = np.asarray(payload["time_grid"], dtype=float)
    modal_paths = np.asarray(payload["modal_paths"], dtype=float)
    if modal_paths.ndim != 3:
        raise ValueError("modal_paths must have shape (T, N, K).")
    if time_grid.shape[0] != modal_paths.shape[0]:
        raise ValueError("time_grid length must match modal_paths first axis.")

    checked_particles = _validate_indices(
        particle_indices,
        upper=modal_paths.shape[1],
        name="particle_indices",
    )
    checked_modes = _validate_indices(mode_indices, upper=modal_paths.shape[2], name="mode_indices")
    trajectories = modal_paths[:, checked_particles][:, :, checked_modes]

    labels: list[str] = []
    for particle in checked_particles:
        for mode in checked_modes:
            labels.append(f"particle={particle}, mode={mode}")
    flattened_trajectories = trajectories.reshape(time_grid.shape[0], -1)

    field_paths = payload.get("field_paths")
    field_time_indices = payload.get("field_time_indices")
    if field_paths is not None and field_time_indices is not None:
        fields = np.asarray(field_paths, dtype=float)
        time_indices = np.asarray(field_time_indices, dtype=int)
        if fields.ndim != 3:
            raise ValueError("field_paths must have shape (S, N, X).")
        if time_indices.shape != (fields.shape[0],):
            raise ValueError("field_time_indices shape must match field_paths first axis.")
        sampled_fields = fields[:, checked_particles, :].mean(axis=1)
        field_times = time_grid[time_indices]
        x_grid = (
            np.asarray(field_x_grid, dtype=float)
            if field_x_grid is not None
            else np.linspace(0.0, 1.0, num=sampled_fields.shape[1], dtype=float)
        )
    else:
        sampled_fields, field_times, x_grid = _reconstruct_field_profiles(
            modal_paths=modal_paths,
            time_grid=time_grid,
            particle_indices=np.asarray(checked_particles, dtype=int),
            field_sample_indices=field_sample_indices,
            field_x_grid=field_x_grid,
            field_reconstructor=field_reconstructor,
        )

    return ModalFieldFigureData(
        time_grid=time_grid,
        modal_trajectories=flattened_trajectories,
        trajectory_labels=tuple(labels),
        field_profiles=sampled_fields,
        field_times=field_times,
        field_x_grid=x_grid,
    )


def prepare_fixed_time_state_cloud_comparison_data(
    cloud_a: CloudFeatureData | Mapping[str, object],
    cloud_b: CloudFeatureData | Mapping[str, object],
    *,
    label_a: str = "Particle",
    label_b: str = "Limit",
    feature_indices: tuple[int, int] = (0, 1),
) -> CloudComparisonFigureData:
    """Prepare fixed-time cloud comparison inputs on two selected feature axes."""
    values_a, feature_names_a = _extract_cloud_values(cloud_a)
    values_b, feature_names_b = _extract_cloud_values(cloud_b)
    idx_x, idx_y = feature_indices
    _validate_feature_indices(values_a.shape[1], feature_indices)
    _validate_feature_indices(values_b.shape[1], feature_indices)
    if feature_names_a[idx_x] != feature_names_b[idx_x] or feature_names_a[idx_y] != feature_names_b[idx_y]:
        raise ValueError("Compared clouds must share feature names for selected axes.")
    return CloudComparisonFigureData(
        cloud_a=values_a[:, [idx_x, idx_y]],
        cloud_b=values_b[:, [idx_x, idx_y]],
        label_a=label_a,
        label_b=label_b,
        x_label=feature_names_a[idx_x],
        y_label=feature_names_a[idx_y],
    )


def prepare_path_cloud_embedding_comparison_data(
    embedding_a: PCAEmbeddingResult | Mapping[str, object],
    embedding_b: PCAEmbeddingResult | Mapping[str, object],
    *,
    label_a: str = "Particle",
    label_b: str = "Limit",
) -> CloudComparisonFigureData:
    """Prepare 2D path-cloud embedding comparisons from serialized PCA payloads."""
    emb_a = _extract_projected_values(embedding_a)
    emb_b = _extract_projected_values(embedding_b)
    if emb_a.shape[1] < 2 or emb_b.shape[1] < 2:
        raise ValueError("Path-cloud embeddings require at least two PCA components.")
    return CloudComparisonFigureData(
        cloud_a=emb_a[:, :2],
        cloud_b=emb_b[:, :2],
        label_a=label_a,
        label_b=label_b,
        x_label="PC1",
        y_label="PC2",
    )


def prepare_discrepancy_vs_n_data(
    study: ConvergenceStudyResult | Mapping[str, object] | PathLike,
    *,
    metric: Literal["pathspace", "fixed_time"] = "pathspace",
    fixed_time: float | None = None,
) -> DiscrepancyCurveData:
    """Prepare discrepancy-vs-N curves from serialized study outputs."""
    entries = _extract_study_entries(study)
    n_values: list[int] = []
    central: list[float] = []
    lower: list[float] = []
    upper: list[float] = []

    for entry in entries:
        n_values.append(int(entry["n_particles"]))
        if metric == "pathspace":
            samples = np.asarray(entry["pathspace_samples"], dtype=float)
            title = "Path-space discrepancy vs N"
            y_label = "Path-space discrepancy"
        else:
            if fixed_time is None:
                raise ValueError("fixed_time must be provided when metric='fixed_time'.")
            fixed_samples = _fixed_time_samples_for_entry(entry=entry, time=fixed_time)
            samples = np.asarray(fixed_samples, dtype=float)
            title = f"Fixed-time discrepancy vs N (t={fixed_time:g})"
            y_label = f"Fixed-time discrepancy (t={fixed_time:g})"
        central.append(float(np.mean(samples)))
        lower.append(float(np.quantile(samples, 0.25)))
        upper.append(float(np.quantile(samples, 0.75)))

    order = np.argsort(np.asarray(n_values, dtype=int))
    n_sorted = np.asarray(n_values, dtype=int)[order]
    central_sorted = np.asarray(central, dtype=float)[order]
    lower_sorted = np.asarray(lower, dtype=float)[order]
    upper_sorted = np.asarray(upper, dtype=float)[order]
    return DiscrepancyCurveData(
        n_values=n_sorted,
        central=central_sorted,
        lower=lower_sorted,
        upper=upper_sorted,
        y_label=y_label,
        title=title,
    )


def prepare_probability_vs_n_data(
    study: ConvergenceStudyResult | Mapping[str, object] | PathLike,
    *,
    epsilon: float,
    source: Literal["pathspace", "fixed_time"] = "pathspace",
    fixed_time: float | None = None,
) -> ProbabilityCurveData:
    """Prepare ``P(error > epsilon)`` curves versus ``N`` from study outputs."""
    if epsilon < 0.0:
        raise ValueError("epsilon must be non-negative.")
    entries = _extract_study_entries(study)
    n_values: list[int] = []
    probabilities: list[float] = []

    for entry in entries:
        n_values.append(int(entry["n_particles"]))
        if source == "pathspace":
            curve = entry["pathspace_probability_curve"]
            title = f"P(path error > {epsilon:g}) vs N"
        else:
            if fixed_time is None:
                raise ValueError("fixed_time must be provided when source='fixed_time'.")
            curve = _fixed_time_probability_curve_for_entry(entry=entry, time=fixed_time)
            title = f"P(fixed-time error > {epsilon:g}) vs N (t={fixed_time:g})"
        probabilities.append(_estimate_for_epsilon(curve=curve, epsilon=epsilon))

    order = np.argsort(np.asarray(n_values, dtype=int))
    return ProbabilityCurveData(
        n_values=np.asarray(n_values, dtype=int)[order],
        probabilities=np.asarray(probabilities, dtype=float)[order],
        epsilon=float(epsilon),
        title=title,
    )


def plot_dgm_kernel_and_adjacency(
    data: DGMKernelFigureData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot continuum DGM kernels and finite-N matrix approximants."""
    plt = _require_matplotlib()
    s = style or FigureStyle()
    n_values = sorted(data.adjacency_by_n)
    fig, axes = plt.subplots(2, 1 + len(n_values), figsize=(3.8 * (1 + len(n_values)), 6.8), dpi=s.dpi)

    im_w = axes[0, 0].imshow(data.w_values, origin="lower", cmap=s.cmap, aspect="auto")
    axes[0, 0].set_title("Kernel W(alpha, beta)")
    axes[0, 0].set_xlabel("beta")
    axes[0, 0].set_ylabel("alpha")
    fig.colorbar(im_w, ax=axes[0, 0], fraction=0.045, pad=0.04)

    im_what = axes[1, 0].imshow(data.what_values, origin="lower", cmap=s.cmap, aspect="auto")
    axes[1, 0].set_title("Kernel What(alpha, beta)")
    axes[1, 0].set_xlabel("beta")
    axes[1, 0].set_ylabel("alpha")
    fig.colorbar(im_what, ax=axes[1, 0], fraction=0.045, pad=0.04)

    for col, n in enumerate(n_values, start=1):
        adjacency_w, adjacency_what = data.adjacency_by_n[n]
        im_aw = axes[0, col].imshow(adjacency_w, origin="lower", cmap=s.cmap, aspect="auto")
        axes[0, col].set_title(f"A^N (N={n})")
        axes[0, col].set_xlabel("j")
        axes[0, col].set_ylabel("i")
        fig.colorbar(im_aw, ax=axes[0, col], fraction=0.045, pad=0.04)

        im_ah = axes[1, col].imshow(adjacency_what, origin="lower", cmap=s.cmap, aspect="auto")
        axes[1, col].set_title(f"Ahat^N (N={n})")
        axes[1, col].set_xlabel("j")
        axes[1, col].set_ylabel("i")
        fig.colorbar(im_ah, ax=axes[1, col], fraction=0.045, pad=0.04)

    fig.suptitle("DGM kernels and finite-N approximants", fontsize=13)
    fig.tight_layout()
    return fig


def plot_modal_trajectories_and_fields(
    data: ModalFieldFigureData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot representative modal trajectories and mean field profiles."""
    plt = _require_matplotlib()
    s = style or FigureStyle()
    fig, axes = plt.subplots(1, 2, figsize=s.figure_size, dpi=s.dpi)

    for idx in range(data.modal_trajectories.shape[1]):
        axes[0].plot(
            data.time_grid,
            data.modal_trajectories[:, idx],
            lw=s.line_width,
            alpha=s.line_alpha,
            label=data.trajectory_labels[idx],
        )
    axes[0].set_title("Representative modal trajectories")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("modal coefficient")
    axes[0].grid(alpha=s.grid_alpha)
    axes[0].legend(fontsize=8, frameon=False, ncol=2)

    for idx in range(data.field_profiles.shape[0]):
        axes[1].plot(
            data.field_x_grid,
            data.field_profiles[idx],
            lw=s.line_width,
            alpha=s.line_alpha,
            label=f"t={data.field_times[idx]:.3g}",
        )
    axes[1].set_title("Reconstructed field profiles")
    axes[1].set_xlabel("x")
    axes[1].set_ylabel("u(x)")
    axes[1].grid(alpha=s.grid_alpha)
    axes[1].legend(fontsize=8, frameon=False)

    fig.tight_layout()
    return fig


def plot_fixed_time_state_cloud_comparison(
    data: CloudComparisonFigureData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot fixed-time cloud comparison scatter."""
    return _plot_two_cloud_scatter(data=data, title="Fixed-time state-cloud comparison", style=style)


def plot_path_cloud_embedding_comparison(
    data: CloudComparisonFigureData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot path-cloud embedding comparison scatter."""
    return _plot_two_cloud_scatter(data=data, title="Path-cloud embedding comparison", style=style)


def plot_discrepancy_vs_n_curve(
    data: DiscrepancyCurveData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot discrepancy-vs-N with an interquartile ribbon."""
    plt = _require_matplotlib()
    s = style or FigureStyle()
    fig, ax = plt.subplots(1, 1, figsize=s.figure_size, dpi=s.dpi)
    ax.plot(data.n_values, data.central, marker="o", lw=s.line_width, alpha=s.line_alpha, label="mean")
    ax.fill_between(data.n_values, data.lower, data.upper, alpha=0.22, label="IQR")
    ax.set_title(data.title)
    ax.set_xlabel("N")
    ax.set_ylabel(data.y_label)
    ax.grid(alpha=s.grid_alpha)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def plot_probability_vs_n_curve(
    data: ProbabilityCurveData,
    *,
    style: FigureStyle | None = None,
) -> Any:
    """Plot empirical exceedance-probability curves versus N."""
    plt = _require_matplotlib()
    s = style or FigureStyle()
    fig, ax = plt.subplots(1, 1, figsize=s.figure_size, dpi=s.dpi)
    ax.plot(data.n_values, data.probabilities, marker="s", lw=s.line_width, alpha=s.line_alpha)
    ax.set_title(data.title)
    ax.set_xlabel("N")
    ax.set_ylabel("P(error > epsilon)")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=s.grid_alpha)
    fig.tight_layout()
    return fig


def export_figure(figure: Any, options: FigureExportOptions) -> list[Path]:
    """Export a Matplotlib figure to configured file formats.

    Args:
        figure: Matplotlib figure handle.
        options: Export destination and format controls.

    Returns:
        list[Path]: Paths of created artifacts.
    """
    output_dir = Path(options.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    for ext in options.formats:
        file_path = output_dir / f"{options.file_stem}.{ext}"
        figure.savefig(
            file_path,
            dpi=int(getattr(figure, "dpi", FigureStyle().dpi)),
            transparent=options.transparent,
            bbox_inches=options.bbox_inches,
        )
        saved_paths.append(file_path)
    return saved_paths


def _plot_two_cloud_scatter(
    *,
    data: CloudComparisonFigureData,
    title: str,
    style: FigureStyle | None,
) -> Any:
    """Render a shared scatter-plot style for two-cloud comparisons."""
    plt = _require_matplotlib()
    s = style or FigureStyle()
    fig, ax = plt.subplots(1, 1, figsize=s.figure_size, dpi=s.dpi)
    ax.scatter(data.cloud_a[:, 0], data.cloud_a[:, 1], alpha=s.point_alpha, s=16, label=data.label_a)
    ax.scatter(data.cloud_b[:, 0], data.cloud_b[:, 1], alpha=s.point_alpha, s=16, label=data.label_b)
    ax.set_title(title)
    ax.set_xlabel(data.x_label)
    ax.set_ylabel(data.y_label)
    ax.grid(alpha=s.grid_alpha)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _reconstruct_field_profiles(
    *,
    modal_paths: np.ndarray,
    time_grid: np.ndarray,
    particle_indices: np.ndarray,
    field_sample_indices: Sequence[int] | None,
    field_x_grid: np.ndarray | None,
    field_reconstructor: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct mean field profiles from modal paths."""
    if field_reconstructor is None:
        raise ValueError(
            "source does not include field_paths; pass field_reconstructor and field_x_grid."
        )
    if field_x_grid is None:
        raise ValueError("field_x_grid is required when field reconstruction is needed.")
    x_grid = np.asarray(field_x_grid, dtype=float)
    if x_grid.ndim != 1 or x_grid.shape[0] <= 1:
        raise ValueError("field_x_grid must be a one-dimensional grid with at least two points.")

    if field_sample_indices is None:
        sample_indices = np.array(
            [0, modal_paths.shape[0] // 2, modal_paths.shape[0] - 1],
            dtype=int,
        )
    else:
        sample_indices = np.asarray(
            _validate_indices(field_sample_indices, upper=modal_paths.shape[0], name="field_sample_indices"),
            dtype=int,
        )

    profiles: list[np.ndarray] = []
    for idx in sample_indices:
        particle_profiles = []
        for particle in particle_indices:
            profile = np.asarray(field_reconstructor(modal_paths[idx, particle], x_grid), dtype=float)
            if profile.shape != x_grid.shape:
                raise ValueError("field_reconstructor must return shape matching field_x_grid.")
            particle_profiles.append(profile)
        profiles.append(np.mean(np.stack(particle_profiles, axis=0), axis=0))
    return np.stack(profiles, axis=0), time_grid[sample_indices], x_grid


def _extract_study_entries(
    study: ConvergenceStudyResult | Mapping[str, object] | PathLike,
) -> list[Mapping[str, object]]:
    """Normalize supported study containers into ``by_n`` entries."""
    if isinstance(study, ConvergenceStudyResult):
        payload: Mapping[str, object] = study.as_dict()
    elif isinstance(study, (str, Path)):
        payload = _load_json_mapping(path=study)
    else:
        payload = study
    by_n = payload.get("by_n")
    if by_n is None or not isinstance(by_n, list) or len(by_n) == 0:
        raise ValueError("study payload must contain a non-empty by_n list.")
    return [entry for entry in by_n if isinstance(entry, Mapping)]


def _fixed_time_samples_for_entry(*, entry: Mapping[str, object], time: float) -> list[float]:
    """Extract fixed-time samples from one per-N study entry."""
    data = entry.get("fixed_time_samples")
    if not isinstance(data, Mapping):
        raise ValueError("fixed_time_samples is missing or invalid.")
    for key, values in data.items():
        if np.isclose(float(key), time, atol=1e-10):
            return [float(value) for value in values]  # type: ignore[arg-type]
    raise ValueError(f"Requested fixed_time={time} not found in fixed_time_samples.")


def _fixed_time_probability_curve_for_entry(
    *,
    entry: Mapping[str, object],
    time: float,
) -> list[Mapping[str, object]]:
    """Extract one fixed-time probability curve from a per-N entry."""
    curves = entry.get("fixed_time_probability_curves")
    if not isinstance(curves, list):
        raise ValueError("fixed_time_probability_curves is missing or invalid.")
    for curve in curves:
        if isinstance(curve, Mapping) and np.isclose(float(curve["time"]), time, atol=1e-10):
            estimates = curve.get("estimates")
            if isinstance(estimates, list):
                return [item for item in estimates if isinstance(item, Mapping)]
    raise ValueError(f"Requested fixed_time={time} not found in probability curves.")


def _estimate_for_epsilon(*, curve: Sequence[Mapping[str, object]], epsilon: float) -> float:
    """Extract empirical probability estimate for one epsilon."""
    for item in curve:
        if np.isclose(float(item["epsilon"]), epsilon, atol=1e-10):
            return float(item["estimate"])
    raise ValueError(f"epsilon={epsilon} not found in probability curve.")


def _extract_cloud_values(
    cloud: CloudFeatureData | Mapping[str, object],
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Extract cloud value matrix and feature names from supported inputs."""
    if isinstance(cloud, CloudFeatureData):
        return np.asarray(cloud.values, dtype=float), tuple(cloud.feature_names)
    values = np.asarray(cloud["values"], dtype=float)
    feature_names = tuple(str(name) for name in cloud["feature_names"])  # type: ignore[index]
    if values.ndim != 2:
        raise ValueError("cloud values must have shape (S, F).")
    if len(feature_names) != values.shape[1]:
        raise ValueError("feature_names length must match cloud values feature axis.")
    return values, feature_names


def _extract_projected_values(embedding: PCAEmbeddingResult | Mapping[str, object]) -> np.ndarray:
    """Extract PCA projected values from dataclass or serialized mapping."""
    if isinstance(embedding, PCAEmbeddingResult):
        projected = embedding.projected_values
    else:
        projected = np.asarray(embedding["projected_values"], dtype=float)
    if projected.ndim != 2:
        raise ValueError("projected_values must have shape (S, D).")
    return projected


def _validate_n_values(n_values: Sequence[int]) -> tuple[int, ...]:
    """Validate finite-N selections used by plotting routines."""
    checked = tuple(int(value) for value in n_values)
    if len(checked) == 0:
        raise ValueError("selected_n must be non-empty.")
    if any(value <= 0 for value in checked):
        raise ValueError("selected_n values must be positive.")
    return checked


def _validate_indices(values: Sequence[int], *, upper: int, name: str) -> tuple[int, ...]:
    """Validate integer index selections with explicit bounds."""
    checked = tuple(int(value) for value in values)
    if len(checked) == 0:
        raise ValueError(f"{name} must be non-empty.")
    for value in checked:
        if value < 0 or value >= upper:
            raise ValueError(f"{name} contains out-of-bounds index {value} for upper={upper}.")
    return checked


def _validate_feature_indices(num_features: int, feature_indices: tuple[int, int]) -> None:
    """Validate selected feature indices for scatter comparisons."""
    idx_x, idx_y = feature_indices
    if idx_x < 0 or idx_x >= num_features or idx_y < 0 or idx_y >= num_features:
        raise ValueError("feature_indices are out of bounds for given cloud feature count.")


def _coerce_mapping(source: Mapping[str, object] | Any) -> Mapping[str, object]:
    """Convert common result objects into mapping payloads."""
    if isinstance(source, Mapping):
        return source
    payload = {
        "time_grid": getattr(source, "time_grid", None),
        "modal_paths": getattr(source, "modal_paths", None),
        "field_paths": getattr(source, "field_paths", None),
        "field_time_indices": getattr(source, "field_time_indices", None),
    }
    if payload["time_grid"] is None or payload["modal_paths"] is None:
        raise ValueError("source must provide time_grid and modal_paths.")
    return payload


def _load_json_mapping(*, path: PathLike) -> Mapping[str, object]:
    """Load JSON file payload for serialized study outputs."""
    import json

    file_path = Path(path)
    return json.loads(file_path.read_text(encoding="utf-8"))


def _require_matplotlib() -> Any:
    """Import Matplotlib lazily with a clear optional-dependency error."""
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("matplotlib is required for static figure generation.") from exc
    return plt


__all__ = [
    "CloudComparisonFigureData",
    "DGMKernelFigureData",
    "DiscrepancyCurveData",
    "FigureExportOptions",
    "FigureStyle",
    "ModalFieldFigureData",
    "ProbabilityCurveData",
    "export_figure",
    "plot_dgm_kernel_and_adjacency",
    "plot_discrepancy_vs_n_curve",
    "plot_fixed_time_state_cloud_comparison",
    "plot_modal_trajectories_and_fields",
    "plot_path_cloud_embedding_comparison",
    "plot_probability_vs_n_curve",
    "prepare_dgm_kernel_figure_data",
    "prepare_discrepancy_vs_n_data",
    "prepare_fixed_time_state_cloud_comparison_data",
    "prepare_modal_field_figure_data",
    "prepare_path_cloud_embedding_comparison_data",
    "prepare_probability_vs_n_data",
]
