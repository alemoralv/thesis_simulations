# Interface Contracts (Initial Placeholders)

This file defines the initial public interfaces expected in later implementation phases.
Names and signatures here are contractual and must not be changed silently.

## `src/config`

```python
from pathlib import Path
from typing import Any, Mapping

from pydantic import BaseModel

class BasisConfig(BaseModel):
    K: int
    domain_length: float
    boundary_condition: str

class GeneratorConfig(BaseModel):
    nu: float
    kappa: float

class TimeGridConfig(BaseModel):
    T: float
    dt: float
    num_steps: int

class KernelConfig(BaseModel):
    drift_family: str
    drift_parameters: dict[str, float]
    diffusion_family: str
    diffusion_parameters: dict[str, float]

class InteractionConfig(BaseModel):
    drift_family: str
    diffusion_family: str
    diffusion_output: str
    drift_amplitude: float
    drift_scale: float
    drift_pair_scale: float
    diffusion_floor: float
    diffusion_amplitude: float
    diffusion_scale: float
    diffusion_pair_scale: float
    mode_decay_rate: float

class GraphDiscretizationConfig(BaseModel):
    label_grid_size_M: int
    quadrature_rule: str

class ParticleSystemConfig(BaseModel):
    N_list: list[int]
    number_of_replicas_R: int
    number_of_outer_trials_S: int

class IndependentProcessConfig(BaseModel):
    picard_max_iterations: int
    picard_tolerance: float

class ObservableConfig(BaseModel):
    track_path_functionals: bool
    include_fixed_time_empirical: bool
    include_probability_curves: bool

class DiagnosticConfig(BaseModel):
    fixed_diagnostic_times: list[float]
    output_directory: str
    artifacts_directory: str

class ExperimentConfig(BaseModel):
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

def get_default_config() -> ExperimentConfig: ...
def load_config(path: str | Path) -> ExperimentConfig: ...
def save_config(config: ExperimentConfig, path: str | Path) -> None: ...
def validate_config(config: ExperimentConfig | Mapping[str, Any]) -> ExperimentConfig: ...
```

## `src/basis`

```python
import numpy as np

class SpectralBasis:
    def __init__(self, n_modes: int) -> None: ...
    def eigenvalues(self, nu: float, kappa: float) -> np.ndarray: ...
    def project_field(self, field_values: np.ndarray, x_grid: np.ndarray) -> np.ndarray: ...
    def reconstruct_field(self, modal_coeffs: np.ndarray, x_grid: np.ndarray) -> np.ndarray: ...
```

## `src/dgm`

```python
from dataclasses import dataclass
from typing import Callable, Literal
import numpy as np

Kernel = Callable[[float, float], float]
KernelFamily = Literal["constant", "cosine", "mixed_smooth_localized"]
SamplingConvention = Literal["left", "midpoint"]

@dataclass(frozen=True)
class LabelCell:
    index: int
    left: float
    right: float
    sample_point: float

def constant_kernel(value: float) -> Kernel: ...
def cosine_kernel(
    *,
    amplitude: float = 1.0,
    frequency: float = 1.0,
    phase: float = 0.0,
    offset: float = 0.0
) -> Kernel: ...
def mixed_smooth_localized_kernel(
    *,
    smooth_amplitude: float = 0.5,
    smooth_frequency: float = 1.0,
    smooth_phase: float = 0.0,
    local_amplitude: float = 0.5,
    local_center_alpha: float = 0.5,
    local_center_beta: float = 0.5,
    local_bandwidth: float = 0.12,
    offset: float = 0.0
) -> Kernel: ...
def make_kernel(family: KernelFamily, parameters: dict[str, float] | None = None) -> Kernel: ...

def build_label_cells(n: int, convention: SamplingConvention = "midpoint") -> list[LabelCell]: ...
def build_label_grid(n: int, convention: SamplingConvention = "midpoint") -> np.ndarray: ...
def discretize_kernel(
    kernel: Kernel,
    alpha_grid: np.ndarray,
    beta_grid: np.ndarray
) -> np.ndarray: ...
def build_adjacency_matrix(
    kernel: Kernel,
    n: int,
    *,
    convention: SamplingConvention = "midpoint",
    apply_uniform_weight: bool = False,
    enforce_symmetry: bool = False
) -> np.ndarray: ...
def build_dgm_matrices(
    w_kernel: Kernel,
    what_kernel: Kernel,
    n: int,
    *,
    convention: SamplingConvention = "midpoint",
    apply_uniform_weight: bool = False,
    enforce_symmetry: bool = False
) -> tuple[np.ndarray, np.ndarray]: ...
def d_infinity_proxy_from_kernels(
    kernel_a: Kernel,
    kernel_b: Kernel,
    *,
    n: int,
    convention: SamplingConvention = "midpoint"
) -> float: ...
def d_infinity_proxy_from_matrices(matrix_a: np.ndarray, matrix_b: np.ndarray) -> float: ...
def discretization_sup_error_proxy(
    kernel: Kernel,
    matrix: np.ndarray,
    *,
    sample_count: int = 256
) -> float: ...
def pairwise_dgm_distance_proxy(
    matrix_w_a: np.ndarray,
    matrix_what_a: np.ndarray,
    matrix_w_b: np.ndarray,
    matrix_what_b: np.ndarray,
    *,
    what_weight: float = 1.0
) -> float: ...
```

## `src/dynamics`

```python
from dataclasses import dataclass
from typing import Callable, Literal
import numpy as np
from src.config.schemas import InteractionConfig
from src.solvers.exponential_euler import ExponentialEulerStepper

class ParticleSystemState:
    def __init__(self, coeffs: np.ndarray, time: float) -> None: ...

class ContinuumLawSummary:
    def __init__(self, mean_by_label: np.ndarray, cov_by_label: np.ndarray, time_grid: np.ndarray) -> None: ...

def g_modal(x: np.ndarray, y: np.ndarray, params: InteractionConfig) -> np.ndarray: ...
def h_modal(x: np.ndarray, y: np.ndarray, params: InteractionConfig) -> np.ndarray: ...

def drift_particle(
    coeff_i: np.ndarray,
    coeff_all: np.ndarray,
    adjacency: np.ndarray,
    alpha_index: int
) -> np.ndarray: ...

def diffusion_particle(
    coeff_i: np.ndarray,
    coeff_all: np.ndarray,
    adjacency_hat: np.ndarray,
    alpha_index: int
) -> np.ndarray: ...

CovarianceKind = Literal["identity", "diagonal", "low_rank"]

@dataclass(frozen=True)
class ModalCovariance:
    kind: CovarianceKind
    n_modes: int
    diagonal: np.ndarray | None
    low_rank_factor: np.ndarray | None

def identity_modal_covariance(n_modes: int) -> ModalCovariance: ...
def diagonal_modal_covariance(diagonal: np.ndarray) -> ModalCovariance: ...
def low_rank_modal_covariance(low_rank_factor: np.ndarray) -> ModalCovariance: ...

def generate_particle_brownian_increments(
    *,
    num_steps: int,
    num_particles: int,
    dt: float,
    covariance: ModalCovariance,
    rng: np.random.Generator
) -> np.ndarray: ...

def generate_independent_replica_brownian_increments(
    *,
    num_steps: int,
    num_replicas: int,
    num_labels: int,
    dt: float,
    covariance: ModalCovariance,
    rng: np.random.Generator
) -> np.ndarray: ...

PairwiseInteractionMap = Callable[[np.ndarray, np.ndarray], np.ndarray]
FieldReconstructor = Callable[[np.ndarray, np.ndarray], np.ndarray]

@dataclass(frozen=True)
class ParticleSystemMetadata:
    num_particles: int
    num_modes: int
    num_steps: int
    dt: float
    seed: int | None
    drift_scale: float
    diffusion_scale: float

@dataclass(frozen=True)
class ParticleSystemSimulationResult:
    time_grid: np.ndarray
    modal_paths: np.ndarray
    field_paths: np.ndarray | None
    field_time_indices: np.ndarray | None
    metadata: ParticleSystemMetadata

def simulate_particle_system_single_n(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    stepper: ExponentialEulerStepper,
    adjacency: np.ndarray,
    adjacency_hat: np.ndarray,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
    brownian_increments: np.ndarray,
    field_grid: np.ndarray | None = None,
    field_reconstructor: FieldReconstructor | None = None,
    field_subsample_stride: int = 1,
    seed: int | None = None
) -> ParticleSystemSimulationResult: ...
```

## `src/solvers`

```python
import numpy as np
from dataclasses import dataclass
from typing import Protocol

class DriftCallback(Protocol):
    def __call__(self, state: np.ndarray, time: float) -> np.ndarray: ...

class DiffusionCallback(Protocol):
    def __call__(self, state: np.ndarray, time: float) -> np.ndarray: ...

@dataclass(frozen=True)
class SemigroupFactors:
    linear_factor: np.ndarray
    drift_factor: np.ndarray

def precompute_semigroup_factors(linear_eigs: np.ndarray, dt: float) -> SemigroupFactors: ...

class ExponentialEulerStepper:
    def __init__(self, linear_eigs: np.ndarray, dt: float) -> None: ...
    def apply_linear_semigroup(self, state: np.ndarray) -> np.ndarray: ...
    def evaluate_drift_term(
        self,
        state: np.ndarray,
        time: float,
        drift_callback: DriftCallback
    ) -> np.ndarray: ...
    def evaluate_diffusion_term(
        self,
        state: np.ndarray,
        time: float,
        diffusion_callback: DiffusionCallback,
        brownian_increment: np.ndarray
    ) -> np.ndarray: ...
    def step(
        self,
        state: np.ndarray,
        time: float,
        drift_callback: DriftCallback,
        diffusion_callback: DiffusionCallback,
        brownian_increment: np.ndarray
    ) -> np.ndarray: ...

def simulate_modal_system(
    *,
    initial_state: np.ndarray,
    time_grid: np.ndarray,
    linear_eigs: np.ndarray,
    drift_callback: DriftCallback,
    diffusion_callback: DiffusionCallback,
    brownian_increments: np.ndarray
) -> np.ndarray: ...

def build_time_grid(*, T: float, dt: float, num_steps: int | None = None) -> np.ndarray: ...
def infer_dt(time_grid: np.ndarray) -> float: ...

PairwiseInteractionMap = Callable[[np.ndarray, np.ndarray], np.ndarray]

class LawSummaryRepresentation(Protocol):
    def conditional_expectation(
        self,
        *,
        state: np.ndarray,
        beta_index: int,
        time_index: int,
        interaction_map: PairwiseInteractionMap
    ) -> np.ndarray: ...

@dataclass(frozen=True)
class EmpiricalPathLawSummary:
    modal_paths: np.ndarray  # (R, M, T, K)

@dataclass(frozen=True)
class PicardFixedPointDiagnostics:
    converged: bool
    stopping_reason: Literal["tolerance_reached", "max_iterations_reached"]
    iterations_completed: int
    tolerance: float
    final_delta: float

@dataclass(frozen=True)
class PicardLimitResult:
    label_ensemble: LabelIndexedPathEnsemble
    averaged_law: AveragedPathLawSurrogate
    convergence_history: np.ndarray
    diagnostics: PicardFixedPointDiagnostics

def build_effective_coefficients(
    *,
    alpha_index: int,
    time_index: int,
    state: np.ndarray,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    quadrature_weights: np.ndarray,
    summary: LawSummaryRepresentation,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap
) -> tuple[np.ndarray, np.ndarray]: ...

def simulate_picard_iteration(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    stepper: ExponentialEulerStepper,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    quadrature_weights: np.ndarray,
    brownian_increments: np.ndarray,
    summary: LawSummaryRepresentation,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap
) -> np.ndarray: ...

def default_picard_delta(previous_paths: np.ndarray, next_paths: np.ndarray) -> float: ...

def run_picard_limit(
    *,
    initial_modal_states: np.ndarray,
    time_grid: np.ndarray,
    linear_eigs: np.ndarray,
    drift_kernel_matrix: np.ndarray,
    diffusion_kernel_matrix: np.ndarray,
    drift_interaction_map: PairwiseInteractionMap,
    diffusion_interaction_map: PairwiseInteractionMap,
    brownian_increments: np.ndarray,
    labels: np.ndarray | None = None,
    quadrature_weights: np.ndarray | None = None,
    max_iterations: int = 30,
    tolerance: float = 1e-6,
    initial_law_paths: np.ndarray | None = None,
    summary_builder: Callable[[np.ndarray], LawSummaryRepresentation] | None = None,
    convergence_diagnostic: Callable[[np.ndarray, np.ndarray], float] | None = None
) -> PicardLimitResult: ...
```

## `src/observables`

```python
from dataclasses import dataclass
from typing import Callable, Sequence
import numpy as np

PathFunctional = Callable[[np.ndarray, np.ndarray], float]
MarginalFunctional = Callable[[np.ndarray], float]
FeatureFunctional = Callable[[np.ndarray], float]
PathFeatureMap = Callable[[np.ndarray, np.ndarray], np.ndarray]
FixedTimeFeatureMap = Callable[[np.ndarray], np.ndarray]

@dataclass(frozen=True)
class LabelIndexedPathEnsemble:
    labels: np.ndarray
    time_grid: np.ndarray
    modal_paths: np.ndarray  # (R, M, T, K)

@dataclass(frozen=True)
class FixedTimeMarginalEnsemble:
    labels: np.ndarray
    time: float
    modal_samples: np.ndarray  # (R, M, K)

@dataclass(frozen=True)
class PathFeatureEmbedding:
    labels: np.ndarray
    feature_names: tuple[str, ...]
    feature_values: np.ndarray  # (R, M, F)

@dataclass(frozen=True)
class AveragedPathLawSurrogate:
    time_grid: np.ndarray
    modal_paths: np.ndarray  # (S, T, K)
    source_num_labels: int

@dataclass(frozen=True)
class AveragedMarginalLawSurrogate:
    time: float
    modal_samples: np.ndarray  # (S, K)
    source_num_labels: int

@dataclass(frozen=True)
class AveragedFeatureLawSurrogate:
    feature_names: tuple[str, ...]
    feature_values: np.ndarray  # (S, F)
    source_num_labels: int

@dataclass(frozen=True)
class PathTestFunction:
    name: str
    feature_map: PathFeatureMap
    weights: np.ndarray
    bias: float
    scale: float

@dataclass(frozen=True)
class FixedTimeTestFunction:
    name: str
    feature_map: FixedTimeFeatureMap
    weights: np.ndarray
    bias: float
    scale: float

def extract_time_marginal(
    ensemble: LabelIndexedPathEnsemble,
    *,
    time: float | None = None,
    time_index: int | None = None,
    atol: float = 1e-10
) -> FixedTimeMarginalEnsemble: ...

def empirical_path_functional_mean_by_label(
    ensemble: LabelIndexedPathEnsemble,
    functional: PathFunctional
) -> np.ndarray: ...
def empirical_path_functional_mean_averaged(
    ensemble: LabelIndexedPathEnsemble,
    functional: PathFunctional
) -> float: ...
def empirical_marginal_functional_mean_by_label(
    marginal: FixedTimeMarginalEnsemble,
    functional: MarginalFunctional
) -> np.ndarray: ...
def empirical_marginal_functional_mean_averaged(
    marginal: FixedTimeMarginalEnsemble,
    functional: MarginalFunctional
) -> float: ...

def average_path_ensemble_over_labels(
    ensemble: LabelIndexedPathEnsemble
) -> AveragedPathLawSurrogate: ...
def average_marginal_ensemble_over_labels(
    marginal: FixedTimeMarginalEnsemble
) -> AveragedMarginalLawSurrogate: ...
def average_feature_embedding_over_labels(
    embedding: PathFeatureEmbedding
) -> AveragedFeatureLawSurrogate: ...

def selected_modal_coordinates_at_times(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int],
    sample_times: Sequence[float],
    atol: float = 1e-10
) -> PathFeatureEmbedding: ...
def time_integrals_of_modal_coordinates(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int]
) -> PathFeatureEmbedding: ...
def time_integrated_energy(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int] | None = None
) -> PathFeatureEmbedding: ...
def sup_norms_of_selected_projections(
    ensemble: LabelIndexedPathEnsemble,
    *,
    projection_vectors: np.ndarray
) -> PathFeatureEmbedding: ...
def sup_norms_of_selected_modes(
    ensemble: LabelIndexedPathEnsemble,
    *,
    mode_indices: Sequence[int]
) -> PathFeatureEmbedding: ...
def concatenate_feature_embeddings(
    embeddings: Sequence[PathFeatureEmbedding]
) -> PathFeatureEmbedding: ...

def terminal_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap: ...
def time_integral_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap: ...
def sup_norm_modal_feature_map(mode_indices: Sequence[int]) -> PathFeatureMap: ...
def time_integrated_energy_feature_map(
    mode_indices: Sequence[int] | None = None
) -> PathFeatureMap: ...

def modal_identity_feature_map(mode_indices: Sequence[int]) -> FixedTimeFeatureMap: ...
def modal_abs_feature_map(mode_indices: Sequence[int]) -> FixedTimeFeatureMap: ...
def modal_energy_feature_map(
    mode_indices: Sequence[int] | None = None
) -> FixedTimeFeatureMap: ...

def build_default_path_test_bank(num_modes: int) -> tuple[PathTestFunction, ...]: ...
def build_default_fixed_time_test_bank(num_modes: int) -> tuple[FixedTimeTestFunction, ...]: ...
def evaluate_path_test_bank(
    *,
    paths: np.ndarray,
    time_grid: np.ndarray,
    tests: Sequence[PathTestFunction]
) -> np.ndarray: ...
def evaluate_fixed_time_test_bank(
    *,
    samples: np.ndarray,
    tests: Sequence[FixedTimeTestFunction]
) -> np.ndarray: ...
```

## `src/diagnostics`

```python
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from src.dynamics import ParticleSystemSimulationResult
from src.observables import (
    AveragedMarginalLawSurrogate,
    AveragedPathLawSurrogate,
    FixedTimeMarginalEnsemble,
    FixedTimeTestFunction,
    LabelIndexedPathEnsemble,
    PathTestFunction,
)

@dataclass(frozen=True)
class PathspaceDiscrepancyReport:
    test_names: tuple[str, ...]
    particle_expectations: np.ndarray
    averaged_limit_expectations: np.ndarray
    discrepancies: np.ndarray
    max_discrepancy: float
    mean_abs_discrepancy: float
    median_abs_discrepancy: float
    std_abs_discrepancy: float
    num_particle_samples: int
    num_limit_samples: int
    def as_summary_dict(self) -> dict[str, float]: ...

def estimate_pathspace_discrepancy(
    *,
    particle_empirical_law: (
        ParticleSystemSimulationResult
        | AveragedPathLawSurrogate
        | LabelIndexedPathEnsemble
        | np.ndarray
    ),
    averaged_limit_law: AveragedPathLawSurrogate | LabelIndexedPathEnsemble | np.ndarray,
    tests: Sequence[PathTestFunction],
    particle_time_grid: np.ndarray | None = None,
    averaged_limit_time_grid: np.ndarray | None = None,
    atol: float = 1e-10
) -> PathspaceDiscrepancyReport: ...

@dataclass(frozen=True)
class FixedTimeDiscrepancyReport:
    time: float
    test_names: tuple[str, ...]
    particle_expectations: np.ndarray
    averaged_limit_expectations: np.ndarray
    discrepancies: np.ndarray
    max_discrepancy: float
    mean_abs_discrepancy: float
    median_abs_discrepancy: float
    std_abs_discrepancy: float
    num_particle_samples: int
    num_limit_samples: int
    def as_summary_dict(self) -> dict[str, float]: ...

def estimate_fixed_time_discrepancy(
    *,
    particle_empirical_law: (
        ParticleSystemSimulationResult
        | LabelIndexedPathEnsemble
        | FixedTimeMarginalEnsemble
        | AveragedMarginalLawSurrogate
        | np.ndarray
    ),
    averaged_limit_law: (
        AveragedPathLawSurrogate
        | LabelIndexedPathEnsemble
        | FixedTimeMarginalEnsemble
        | AveragedMarginalLawSurrogate
        | np.ndarray
    ),
    tests: Sequence[FixedTimeTestFunction],
    time: float | None = None,
    time_index: int | None = None,
    particle_time_grid: np.ndarray | None = None,
    averaged_limit_time_grid: np.ndarray | None = None,
    atol: float = 1e-10
) -> FixedTimeDiscrepancyReport: ...

@dataclass(frozen=True)
class ProbabilityEstimate:
    epsilon: float
    estimate: float
    exceedance_count: int
    sample_count: int
    def as_dict(self) -> dict[str, float | int]: ...

def estimate_probability_exceedance(
    *,
    samples: list[float],
    epsilons: list[float]
) -> list[ProbabilityEstimate]: ...
```

## `src/experiments`

```python
from dataclasses import dataclass

from src.config.schemas import ExperimentConfig
from src.diagnostics.probability_estimates import ProbabilityEstimate

@dataclass(frozen=True)
class PathspaceTrialDiagnostics:
    test_names: list[str]
    discrepancies: list[float]
    max_discrepancy: float
    mean_abs_discrepancy: float
    def as_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class FixedTimeTrialDiagnostics:
    time: float
    test_names: list[str]
    discrepancies: list[float]
    max_discrepancy: float
    mean_abs_discrepancy: float
    def as_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class TrialSeedBundle:
    trial_seed: int
    particle_seed: int
    independent_seed: int
    initial_seed: int
    def as_dict(self) -> dict[str, int]: ...

@dataclass(frozen=True)
class TrialResult:
    n_particles: int
    trial_index: int
    seeds: TrialSeedBundle
    pathspace: PathspaceTrialDiagnostics
    fixed_time: list[FixedTimeTrialDiagnostics]
    picard_converged: bool
    picard_iterations: int
    picard_final_delta: float
    def as_dict(self) -> dict[str, object]: ...

def run_trial(
    *,
    cfg: ExperimentConfig,
    n_particles: int,
    trial_index: int,
    base_seed: int | None = None
) -> TrialResult: ...

@dataclass(frozen=True)
class FixedTimeProbabilityCurve:
    time: float
    estimates: list[ProbabilityEstimate]
    def as_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class NConvergenceResult:
    n_particles: int
    trial_results: list[TrialResult]
    pathspace_samples: list[float]
    fixed_time_samples: dict[float, list[float]]
    pathspace_probability_curve: list[ProbabilityEstimate]
    fixed_time_probability_curves: list[FixedTimeProbabilityCurve]
    def as_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class ConvergenceStudyResult:
    n_values: list[int]
    outer_trials: int
    epsilons: list[float]
    by_n: list[NConvergenceResult]
    def as_dict(self) -> dict[str, object]: ...

def run_convergence_study(
    *,
    cfg: ExperimentConfig,
    epsilons: list[float],
    n_list: list[int] | None = None,
    num_trials: int | None = None,
    base_seed: int | None = None
) -> ConvergenceStudyResult: ...
```

## `src/visuals`

```python
from dataclasses import dataclass
from typing import Sequence
import numpy as np

from src.dynamics import ParticleSystemSimulationResult
from src.observables import (
    AveragedMarginalLawSurrogate,
    AveragedPathLawSurrogate,
    FixedTimeMarginalEnsemble,
    LabelIndexedPathEnsemble,
)

@dataclass(frozen=True)
class UmapReadyFeatures:
    feature_names: tuple[str, ...]
    standardized_values: np.ndarray  # (S, F)
    center: np.ndarray  # (F,)
    scale: np.ndarray  # (F,)
    def to_dict(self) -> dict[str, object]: ...

@dataclass(frozen=True)
class PCAEmbeddingResult:
    feature_names: tuple[str, ...]
    projected_values: np.ndarray  # (S, D)
    components: np.ndarray  # (D, F)
    explained_variance: np.ndarray  # (D,)
    explained_variance_ratio: np.ndarray  # (D,)
    center: np.ndarray  # (F,)
    scale: np.ndarray  # (F,)
    singular_values: np.ndarray  # (D,)
    def to_dict(self) -> dict[str, object]: ...

def make_umap_ready_features(
    *,
    values: np.ndarray,
    feature_names: tuple[str, ...],
    center: bool = True,
    scale: bool = True,
    eps: float = 1e-12
) -> UmapReadyFeatures: ...

def compute_pca_embedding(
    *,
    values: np.ndarray,
    feature_names: tuple[str, ...],
    n_components: int = 2,
    center: bool = True,
    scale: bool = False,
    eps: float = 1e-12
) -> PCAEmbeddingResult: ...

@dataclass(frozen=True)
class CloudFeatureData:
    cloud_kind: str
    feature_names: tuple[str, ...]
    values: np.ndarray  # (S, F)
    sample_metadata: dict[str, np.ndarray]
    def to_dict(self) -> dict[str, object]: ...

def prepare_particle_path_cloud_features(
    result: ParticleSystemSimulationResult,
    *,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
    include_time_integrals: bool = True,
    include_energy: bool = True,
    include_sup_norms: bool = True
) -> CloudFeatureData: ...

def prepare_averaged_limit_path_cloud_features(
    surrogate: AveragedPathLawSurrogate,
    *,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None,
    include_time_integrals: bool = True,
    include_energy: bool = True,
    include_sup_norms: bool = True
) -> CloudFeatureData: ...

def prepare_fixed_time_state_cloud_features(
    source: LabelIndexedPathEnsemble | FixedTimeMarginalEnsemble | AveragedMarginalLawSurrogate,
    *,
    time: float | None = None,
    time_index: int | None = None,
    mode_indices: Sequence[int] | None = None,
    include_absolute_values: bool = True,
    include_energy: bool = True
) -> CloudFeatureData: ...

def prepare_particle_path_cloud_embedding(
    result: ParticleSystemSimulationResult,
    *,
    n_components: int = 2,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None
) -> tuple[CloudFeatureData, PCAEmbeddingResult]: ...

def prepare_averaged_limit_path_cloud_embedding(
    surrogate: AveragedPathLawSurrogate,
    *,
    n_components: int = 2,
    mode_indices: Sequence[int] | None = None,
    sample_times: Sequence[float] | None = None
) -> tuple[CloudFeatureData, PCAEmbeddingResult]: ...

def prepare_fixed_time_state_cloud_embedding(
    source: LabelIndexedPathEnsemble | FixedTimeMarginalEnsemble | AveragedMarginalLawSurrogate,
    *,
    n_components: int = 2,
    time: float | None = None,
    time_index: int | None = None,
    mode_indices: Sequence[int] | None = None
) -> tuple[CloudFeatureData, PCAEmbeddingResult]: ...

@dataclass(frozen=True)
class FigureStyle:
    figure_size: tuple[float, float]
    dpi: int
    cmap: str
    point_alpha: float
    line_alpha: float
    line_width: float
    grid_alpha: float

@dataclass(frozen=True)
class FigureExportOptions:
    output_dir: str | Path
    file_stem: str
    formats: tuple[str, ...]
    transparent: bool
    bbox_inches: str

@dataclass(frozen=True)
class DGMKernelFigureData:
    alpha_grid: np.ndarray
    beta_grid: np.ndarray
    w_values: np.ndarray
    what_values: np.ndarray
    adjacency_by_n: dict[int, tuple[np.ndarray, np.ndarray]]

@dataclass(frozen=True)
class ModalFieldFigureData:
    time_grid: np.ndarray
    modal_trajectories: np.ndarray
    trajectory_labels: tuple[str, ...]
    field_profiles: np.ndarray
    field_times: np.ndarray
    field_x_grid: np.ndarray

@dataclass(frozen=True)
class CloudComparisonFigureData:
    cloud_a: np.ndarray
    cloud_b: np.ndarray
    label_a: str
    label_b: str
    x_label: str
    y_label: str

@dataclass(frozen=True)
class DiscrepancyCurveData:
    n_values: np.ndarray
    central: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    y_label: str
    title: str

@dataclass(frozen=True)
class ProbabilityCurveData:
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
    apply_uniform_weight: bool = False
) -> DGMKernelFigureData: ...

def prepare_modal_field_figure_data(
    source: Mapping[str, object] | ParticleSystemSimulationResult,
    *,
    particle_indices: Sequence[int] = (0, 1, 2),
    mode_indices: Sequence[int] = (0, 1),
    field_sample_indices: Sequence[int] | None = None,
    field_x_grid: np.ndarray | None = None,
    field_reconstructor: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None
) -> ModalFieldFigureData: ...

def prepare_fixed_time_state_cloud_comparison_data(
    cloud_a: CloudFeatureData | Mapping[str, object],
    cloud_b: CloudFeatureData | Mapping[str, object],
    *,
    label_a: str = "Particle",
    label_b: str = "Limit",
    feature_indices: tuple[int, int] = (0, 1)
) -> CloudComparisonFigureData: ...

def prepare_path_cloud_embedding_comparison_data(
    embedding_a: PCAEmbeddingResult | Mapping[str, object],
    embedding_b: PCAEmbeddingResult | Mapping[str, object],
    *,
    label_a: str = "Particle",
    label_b: str = "Limit"
) -> CloudComparisonFigureData: ...

def prepare_discrepancy_vs_n_data(
    study: ConvergenceStudyResult | Mapping[str, object] | str | Path,
    *,
    metric: Literal["pathspace", "fixed_time"] = "pathspace",
    fixed_time: float | None = None
) -> DiscrepancyCurveData: ...

def prepare_probability_vs_n_data(
    study: ConvergenceStudyResult | Mapping[str, object] | str | Path,
    *,
    epsilon: float,
    source: Literal["pathspace", "fixed_time"] = "pathspace",
    fixed_time: float | None = None
) -> ProbabilityCurveData: ...

def plot_dgm_kernel_and_adjacency(data: DGMKernelFigureData, *, style: FigureStyle | None = None) -> Any: ...
def plot_modal_trajectories_and_fields(data: ModalFieldFigureData, *, style: FigureStyle | None = None) -> Any: ...
def plot_fixed_time_state_cloud_comparison(
    data: CloudComparisonFigureData,
    *,
    style: FigureStyle | None = None
) -> Any: ...
def plot_path_cloud_embedding_comparison(
    data: CloudComparisonFigureData,
    *,
    style: FigureStyle | None = None
) -> Any: ...
def plot_discrepancy_vs_n_curve(data: DiscrepancyCurveData, *, style: FigureStyle | None = None) -> Any: ...
def plot_probability_vs_n_curve(data: ProbabilityCurveData, *, style: FigureStyle | None = None) -> Any: ...
def export_figure(figure: Any, options: FigureExportOptions) -> list[Path]: ...

@dataclass(frozen=True)
class DashboardManifest:
    config_path: Path
    study_path: Path
    particle_by_n: dict[int, Path]
    limit_by_n: dict[int, Path]
    theorem_reference: str
    corollary_reference: str

@dataclass(frozen=True)
class DashboardDataBundle:
    config: ExperimentConfig
    study_payload: Mapping[str, object]
    particle_payloads: dict[int, Mapping[str, object]]
    limit_payloads: dict[int, Mapping[str, object]]
    theorem_reference: str
    corollary_reference: str

def load_dashboard_bundle(manifest_path: str | Path) -> DashboardDataBundle: ...
def create_dash_app(bundle: DashboardDataBundle) -> Any: ...
```

## `src/utils`

```python
import numpy as np

def make_rng(seed: int) -> np.random.Generator: ...
def spawn_child_rngs(base_seed: int, count: int) -> list[np.random.Generator]: ...
def assert_shape(name: str, arr: np.ndarray, expected: tuple[int, ...]) -> None: ...
```

## Notes

- Import paths shown above are contractual targets and may be realized by package files/modules with matching exports.
- Concrete implementations should preserve these entry points, even if internal decomposition changes.
