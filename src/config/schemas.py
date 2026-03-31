"""Typed configuration schemas for simulation experiments."""

from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    NonNegativeFloat,
    PositiveFloat,
    PositiveInt,
    field_validator,
    model_validator,
)

BoundaryCondition = Literal["dirichlet", "neumann", "periodic"]
KernelFamily = Literal["gaussian", "polynomial", "constant", "power_law"]
InteractionFamily = Literal["saturated_tanh"]
DiffusionOutputKind = Literal["diagonal"]


class BasisConfig(BaseModel):
    """Spectral basis and domain configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    K: PositiveInt
    domain_length: PositiveFloat
    boundary_condition: BoundaryCondition = "dirichlet"


class GeneratorConfig(BaseModel):
    """Linear generator coefficients for the dynamics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    nu: NonNegativeFloat
    kappa: NonNegativeFloat

    @model_validator(mode="after")
    def validate_dissipation(self) -> "GeneratorConfig":
        """Require at least one dissipative coefficient to be positive."""
        if self.nu == 0 and self.kappa == 0:
            msg = "At least one of nu or kappa must be positive."
            raise ValueError(msg)
        return self


class TimeGridConfig(BaseModel):
    """Simulation horizon and temporal discretization."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    T: PositiveFloat
    dt: PositiveFloat
    num_steps: PositiveInt

    @model_validator(mode="after")
    def validate_time_consistency(self) -> "TimeGridConfig":
        """Ensure the step count matches T and dt."""
        expected = self.dt * self.num_steps
        tolerance = max(1e-10, 1e-8 * self.T)
        if abs(expected - self.T) > tolerance:
            msg = (
                "Incompatible time grid: num_steps * dt must equal T "
                f"(got {self.num_steps} * {self.dt} = {expected}, T={self.T})."
            )
            raise ValueError(msg)
        return self


class KernelConfig(BaseModel):
    """Kernel family definitions for drift and diffusion interactions."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drift_family: KernelFamily
    drift_parameters: dict[str, float] = Field(default_factory=dict)
    diffusion_family: KernelFamily
    diffusion_parameters: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_kernels(self) -> "KernelConfig":
        """Validate family-specific kernel parameter requirements."""
        _validate_kernel_parameters(self.drift_family, self.drift_parameters, kernel_role="drift")
        _validate_kernel_parameters(
            self.diffusion_family,
            self.diffusion_parameters,
            kernel_role="diffusion",
        )
        return self


class InteractionConfig(BaseModel):
    """Parameters for bounded Lipschitz pairwise interaction maps."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    drift_family: InteractionFamily = "saturated_tanh"
    diffusion_family: InteractionFamily = "saturated_tanh"
    diffusion_output: DiffusionOutputKind = "diagonal"

    drift_amplitude: NonNegativeFloat = 0.8
    drift_scale: PositiveFloat = 1.0
    drift_pair_scale: PositiveFloat = 1.0

    diffusion_floor: NonNegativeFloat = 0.15
    diffusion_amplitude: NonNegativeFloat = 0.4
    diffusion_scale: PositiveFloat = 1.0
    diffusion_pair_scale: PositiveFloat = 1.0

    mode_decay_rate: NonNegativeFloat = 0.05

    @model_validator(mode="after")
    def validate_parameterization(self) -> "InteractionConfig":
        """Validate interaction family and parameter constraints."""
        if self.drift_family != "saturated_tanh":
            raise ValueError("drift_family must be 'saturated_tanh'.")
        if self.diffusion_family != "saturated_tanh":
            raise ValueError("diffusion_family must be 'saturated_tanh'.")
        if self.diffusion_output != "diagonal":
            raise ValueError("diffusion_output must be 'diagonal'.")
        return self


class GraphDiscretizationConfig(BaseModel):
    """Label-space discretization choices for DGM quadrature."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label_grid_size_M: int = Field(gt=1)
    quadrature_rule: Literal["uniform", "gauss_legendre"] = "uniform"


class ParticleSystemConfig(BaseModel):
    """Finite particle-system sampling controls."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    N_list: list[PositiveInt]
    number_of_replicas_R: PositiveInt
    number_of_outer_trials_S: PositiveInt

    @field_validator("N_list")
    @classmethod
    def validate_n_list(cls, values: list[int]) -> list[int]:
        """Require strictly increasing and unique particle sizes."""
        if len(values) == 0:
            raise ValueError("N_list must contain at least one particle size.")
        if sorted(set(values)) != values:
            raise ValueError("N_list must be strictly increasing with unique values.")
        return values


class IndependentProcessConfig(BaseModel):
    """Picard solver controls for the independent-process approximation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    picard_max_iterations: PositiveInt = 30
    picard_tolerance: PositiveFloat = 1e-6


class ObservableConfig(BaseModel):
    """Toggles for computed observables."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    track_path_functionals: bool = True
    include_fixed_time_empirical: bool = True
    include_probability_curves: bool = True


class DiagnosticConfig(BaseModel):
    """Diagnostic scheduling and output locations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fixed_diagnostic_times: list[NonNegativeFloat]
    output_directory: str
    artifacts_directory: str

    @model_validator(mode="after")
    def validate_times_and_directories(self) -> "DiagnosticConfig":
        """Validate sorted unique diagnostic times and non-empty directories."""
        if len(self.fixed_diagnostic_times) == 0:
            raise ValueError("fixed_diagnostic_times must contain at least one time.")
        if sorted(set(self.fixed_diagnostic_times)) != self.fixed_diagnostic_times:
            raise ValueError("fixed_diagnostic_times must be strictly increasing and unique.")
        if not self.output_directory.strip():
            raise ValueError("output_directory must be a non-empty path.")
        if not self.artifacts_directory.strip():
            raise ValueError("artifacts_directory must be a non-empty path.")
        return self


class ExperimentConfig(BaseModel):
    """Top-level typed experiment configuration."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    basis: BasisConfig
    generator: GeneratorConfig
    time_grid: TimeGridConfig
    kernels: KernelConfig
    interactions: InteractionConfig
    graph_discretization: GraphDiscretizationConfig
    particle_system: ParticleSystemConfig
    independent_process: IndependentProcessConfig
    observables: ObservableConfig
    diagnostics: DiagnosticConfig
    random_seeds: dict[str, int]

    @field_validator("random_seeds")
    @classmethod
    def validate_random_seeds(cls, value: dict[str, int]) -> dict[str, int]:
        """Require at least one named non-negative integer seed."""
        if not value:
            raise ValueError("random_seeds must not be empty.")
        for name, seed in value.items():
            if not name.strip():
                raise ValueError("random_seeds keys must be non-empty.")
            if seed < 0:
                raise ValueError("random seeds must be non-negative integers.")
        return value

    @model_validator(mode="after")
    def validate_cross_field_compatibility(self) -> "ExperimentConfig":
        """Validate cross-object compatibility constraints."""
        for diag_time in self.diagnostics.fixed_diagnostic_times:
            if diag_time > self.time_grid.T:
                msg = (
                    "Each diagnostic time must satisfy t <= T "
                    f"(found t={diag_time}, T={self.time_grid.T})."
                )
                raise ValueError(msg)
            step_position = diag_time / self.time_grid.dt
            rounded = round(step_position)
            if abs(step_position - rounded) > 1e-8:
                msg = (
                    "Each diagnostic time must align to the time grid dt "
                    f"(found t={diag_time}, dt={self.time_grid.dt})."
                )
                raise ValueError(msg)
        return self


def _validate_kernel_parameters(
    family: KernelFamily,
    parameters: dict[str, float],
    *,
    kernel_role: str,
) -> None:
    """Validate family-specific kernel parameter dictionaries.

    Args:
        family: Selected kernel family name.
        parameters: Numeric kernel parameters for the family.
        kernel_role: Human-readable role (drift or diffusion) for error messages.
    """
    if family == "gaussian":
        bandwidth = parameters.get("bandwidth")
        if bandwidth is None or bandwidth <= 0:
            raise ValueError(f"{kernel_role} gaussian kernel requires bandwidth > 0.")
        return

    if family == "constant":
        if "value" not in parameters:
            raise ValueError(f"{kernel_role} constant kernel requires 'value'.")
        return

    if family == "polynomial":
        degree = parameters.get("degree")
        if degree is None:
            raise ValueError(f"{kernel_role} polynomial kernel requires 'degree'.")
        if degree < 0 or int(degree) != degree:
            raise ValueError(f"{kernel_role} polynomial degree must be a non-negative integer.")
        return

    if family == "power_law":
        scale = parameters.get("scale")
        exponent = parameters.get("exponent")
        if scale is None or scale <= 0:
            raise ValueError(f"{kernel_role} power_law kernel requires scale > 0.")
        if exponent is None or exponent <= 0:
            raise ValueError(f"{kernel_role} power_law kernel requires exponent > 0.")
        return

    raise ValueError(f"Unsupported {kernel_role} kernel family: {family}")


__all__ = [
    "BasisConfig",
    "DiagnosticConfig",
    "ExperimentConfig",
    "GeneratorConfig",
    "GraphDiscretizationConfig",
    "IndependentProcessConfig",
    "InteractionConfig",
    "KernelConfig",
    "ObservableConfig",
    "ParticleSystemConfig",
    "TimeGridConfig",
]
