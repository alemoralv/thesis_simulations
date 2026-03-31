# Progress Log

## 2026-03-31

- Initialized repository skeleton for a research-grade Hilbert-space mean-field simulation with DGMs.
- Added foundational documentation:
  - `README.md`
  - `docs/project_contract.md`
  - `docs/interface_contracts.md`
  - `docs/model_spec.md`
- Created package scaffolding files:
  - `pyproject.toml`
  - `src/__init__.py`
  - `tests/__init__.py`
- Defined initial module interface contracts for config, basis, dgm, dynamics, solvers, observables, diagnostics, experiments, visuals, and utils.
- Implemented a central typed configuration system in `src/config` with `pydantic` schemas, baseline defaults, I/O helpers (`load_config`, `save_config`, `validate_config`), and validation/round-trip tests.
- Updated `docs/interface_contracts.md` with exact configuration class and function signatures.
- Added DGM kernel/discretization/metric modules:
  - `src/dgm/kernels.py`
  - `src/dgm/discretization.py`
  - `src/dgm/metrics.py`
  - `src/dgm/__init__.py`
- Implemented deterministic label-cell discretization using midpoint representatives
  \(\alpha_i^N = (i-0.5)/N\) and documented the associated cell definition
  \(C_i^N=((i-1)/N, i/N]\).
- Implemented configurable deterministic kernels including constant, smooth cosine-type,
  and mixed smooth-plus-localized families.
- Added practical finite-dimensional DGM sup-distance proxies for kernel/matrix comparison
  and discretization error checks on a label grid.
- Added unit tests in `tests/test_dgm_discretization.py` for symmetry handling, boundedness,
  matrix shape and 1/N scaling, and refinement sanity under smooth kernels.
- Updated `docs/model_spec.md` and `docs/interface_contracts.md` to make the midpoint
  discretization convention explicit and consistent.
- Added a finite-dimensional random driver layer for modal simulations:
  - `src/utils/randomness.py`
  - `src/dynamics/noise.py`
  - `tests/test_noise.py`
- Implemented reproducible RNG utilities (`make_rng`, `spawn_child_rngs`) and
  explicit shape validation helpers for stochastic modules.
- Implemented Brownian increment generators for:
  - particle-system runs with output shape `(num_steps, num_particles, K)`,
  - independent-process replicas with output shape `(num_steps, num_replicas, num_labels, K)`.
- Added modal covariance interfaces matching the truncated Hilbert-space setting:
  identity and diagonal covariance, with a low-rank extension path through
  factorized covariance `Q_K = F F^T`.
- Extended interface contracts to include modal noise interfaces and RNG-spawning
  utilities, with no state-update logic introduced in this step.
- Added semigroup-aware modal time-stepping core:
  - `src/solvers/time_grid.py`
  - `src/solvers/exponential_euler.py`
  - `src/solvers/__init__.py`
  - `tests/test_exponential_euler.py`
- Implemented exponential Euler stepping in modal coordinates with explicit separation of:
  - linear semigroup action `exp(Lambda dt)`,
  - nonlinear drift callback,
  - nonlinear diffusion callback,
  - stochastic Brownian increments.
- Added semigroup utility precomputation for diagonal generators:
  `exp(lambda_k dt)` and drift prefactors `(exp(lambda_k dt)-1)/lambda_k` with
  the `lambda_k -> 0` continuous extension.
- Added fixed-step time-grid utilities for uniform grid creation and validated `dt` inference.
- Added tests for deterministic closed-form scalar evolution, vectorized diagonal semigroup
  propagation, stochastic first/second-moment sanity in a zero-linear case, and shape-contract
  failure handling.
- Migration note: solver interface contract now uses callback-based `step(...)` and
  `simulate_modal_system(...)` entry points instead of the earlier placeholder signatures.
- Added flagship modal interaction maps in `src/dynamics/interactions.py`:
  - `g_modal(x, y, params)` for bounded Lipschitz pairwise drift interactions,
  - `h_modal(x, y, params)` for bounded Lipschitz pairwise diffusion interactions.
- Chosen concrete interaction family: saturated `tanh` nonlinearities with exponential
  mode attenuation, configured explicitly through a new `InteractionConfig`.
- Clarified that `h_modal` returns diagonal modal diffusion coefficients (shape `(K,)`),
  not full diffusion matrices.
- Extended typed configuration with `interactions: InteractionConfig` and updated
  baseline defaults in `src/config/defaults.py`.
- Added unit tests in `tests/test_interactions.py` covering:
  - output shape contracts,
  - sampled-input boundedness checks,
  - empirical Lipschitz sanity checks against analytic upper bounds,
  - failure behavior for shape mismatch.
- Updated `docs/model_spec.md` and `docs/interface_contracts.md` to document the
  sharpened flagship interaction formulas and new interfaces.
- Added finite-N particle-system simulation module:
  - `src/dynamics/particle_system.py`
  - `tests/test_particle_system.py`
- Implemented a single-run API `simulate_particle_system_single_n(...)` that:
  - accepts initial modal states, DGM adjacency matrices (`A^N`, `Ahat^N`),
    pairwise interaction maps, semigroup stepping utilities, and Brownian increments;
  - computes full modal path arrays with interaction terms scaled as
    `(1/N) * sum_j (...)` for both drift and diffusion contributions;
  - optionally reconstructs subsampled field snapshots on a provided spatial grid.
- Added reproducibility metadata output for each simulation run, including
  `(N, K, num_steps, dt, seed)` and explicit interaction scaling factors.
- Added particle-system tests covering:
  - output-shape consistency (including field subsampling),
  - deterministic reduction under zero diffusion interaction,
  - uncoupled reduction to pure linear semigroup flow when `A^N=Ahat^N=0`,
  - symmetry sanity for identical initial data and shared noise.
- Migration note: `docs/interface_contracts.md` now includes the particle-system
  simulation result dataclasses and `simulate_particle_system_single_n(...)`
  signature in `src/dynamics`.
- Added empirical law-summary observables for independent-process diagnostics:
  - `src/observables/law_summary.py`
  - `src/observables/path_features.py`
  - `src/observables/__init__.py`
  - `tests/test_law_summary.py`
- Implemented explicit data structures separating:
  - fixed-label empirical law surrogates (`LabelIndexedPathEnsemble`,
    `FixedTimeMarginalEnsemble`, `PathFeatureEmbedding`),
  - label-averaged law surrogates (`AveragedPathLawSurrogate`,
    `AveragedMarginalLawSurrogate`, `AveragedFeatureLawSurrogate`).
- Added helper interfaces for:
  - fixed-time marginal extraction from path ensembles,
  - empirical means of path and fixed-time test functionals,
  - label aggregation into pooled averaged-law surrogates.
- Added path-feature maps usable as bounded-Lipschitz-style test proxies:
  - selected modal coordinates at chosen times,
  - time integrals of selected modal coordinates,
  - time-integrated modal energy,
  - sup norms over time of selected modal projections or selected modes.
- Migration note: `docs/interface_contracts.md` now defines the explicit
  observables contracts used by upcoming independent-process solver and
  diagnostics modules, including the fixed-label vs label-averaged distinction.
- Added independent-process Picard solver module:
  - `src/solvers/picard_limit.py`
  - `tests/test_picard_limit.py`
- Implemented label-discretized Picard iteration on empirical law summaries with:
  - beta-label quadrature for effective drift/diffusion coefficients,
  - replica-wise decoupled trajectory simulation under frozen iterate summaries,
  - iterate-to-iterate convergence diagnostics and fixed-point stopping metadata.
- Added a swappable summary representation protocol (`LawSummaryRepresentation`)
  and default empirical implementation (`EmpiricalPathLawSummary`) so future law
  summaries can be substituted without changing solver loop structure.
- Added Picard tests covering:
  - zero-interaction reduction,
  - one-step Picard consistency,
  - convergence in a trivial uncoupled linear case,
  - invalid-shape failure contract.
- Migration note: `src/solvers` public exports and `docs/interface_contracts.md`
  now include Picard solver dataclasses and entry points.
- Added theorem-facing observable/test-function bank module:
  - `src/observables/test_functions.py`
- Implemented bounded (tanh-saturated) test libraries for:
  - path space trajectories (`Phi_j`) via reusable trajectory feature maps,
  - fixed-time modal states (`varphi_j`) via modal feature maps.
- Added discrepancy estimators comparing:
  - particle empirical law samples,
  - averaged independent-process law surrogates.
- New diagnostics modules:
  - `src/diagnostics/pathspace_discrepancy.py`
  - `src/diagnostics/fixed_time_discrepancy.py`
  - `src/diagnostics/__init__.py`
- Added discrepancy tests in `tests/test_discrepancies.py` covering:
  - expected per-test expectation-gap calculations,
  - single-case zero-discrepancy edge behavior,
  - invalid time-grid/time-selection failure contracts.
- Migration note: `docs/interface_contracts.md` now includes explicit contracts for
  theorem-facing test-function banks and both path-space and fixed-time discrepancy reports.
- Added outer convergence-in-probability experiment orchestration:
  - `src/experiments/run_trial.py`
  - `src/experiments/run_convergence_study.py`
  - `src/experiments/__init__.py`
- Implemented deterministic seed management at the outer-trial layer using
  deterministic `SeedSequence` derivation from `(base_seed, N, trial_index)`,
  producing reproducible yet distinct trial runs.
- Added `src/diagnostics/probability_estimates.py` with empirical exceedance
  estimators for probability curves `P(error > epsilon)` over discrepancy samples.
- Added study-level tests in `tests/test_convergence_study.py` covering:
  - expected per-`N` output structure and probability-curve generation,
  - deterministic reproducibility edge behavior,
  - explicit failure on invalid epsilon thresholds.
- Migration note: `docs/interface_contracts.md` now includes contracts for
  outer trial/study result dataclasses (`TrialResult`, `ConvergenceStudyResult`)
  and probability-estimate interfaces.
- Added visualization-facing embedding and cloud-preparation modules:
  - `src/visuals/embeddings.py`
  - `src/visuals/data_prep.py`
  - `src/visuals/__init__.py`
  - `tests/test_embeddings.py`
- Implemented deterministic low-dimensional PCA embedding using full-SVD with
  canonical sign orientation, plus serializable embedding metadata payloads.
- Implemented optional UMAP-ready preprocessing (centering/scaling with robust
  constant-feature handling) without requiring external manifold dependencies.
- Added comparison-ready cloud data structures and preparation utilities for:
  - particle path ensembles,
  - averaged-limit path surrogates,
  - fixed-time embedded state clouds.
- Added unit tests covering expected shape consistency, deterministic PCA output
  under fixed-seed inputs, constant-feature preprocessing edge behavior, and
  explicit failure contracts for invalid mode selections.
- Migration note: `docs/interface_contracts.md` now defines explicit `src/visuals`
  contracts for feature-cloud preparation and embedding outputs; plotting remains
  intentionally out of scope at this step.
- Added publication-quality static figure generation module:
  - `src/visuals/figures_static.py`
  - `tests/test_figures_static.py`
- Implemented a plotting layer with strict separation between:
  - data preparation for figure payloads,
  - rendering/export functions using consistent style controls.
- Added static figure coverage for:
  - DGM kernel heatmaps and finite-`N` adjacency approximants,
  - representative modal trajectories and reconstructed fields,
  - fixed-time state-cloud comparisons,
  - path-cloud embedding comparisons,
  - discrepancy-vs-`N` curves,
  - empirical exceedance-probability curves `P(error > epsilon)` vs `N`.
- Added support for figure generation directly from serialized experiment outputs
  (`dict` payloads or JSON files for convergence studies).
- Added figure export configuration dataclasses for consistent artifact emission
  across formats (`png`, `pdf`, etc.).
- Migration note: `docs/interface_contracts.md` now includes static-figure
  preparation, plotting, and export interfaces under `src/visuals`.
- Added interactive dashboard layer for serialized flagship outputs:
  - `src/visuals/dashboard.py`
  - `app.py`
  - `tests/test_dashboard.py`
  - `docs/dashboard_usage.md`
- Implemented a thin Dash app that consumes saved JSON artifacts only (manifest,
  config, convergence study, and per-`N` particle/limit payloads) with no live
  experiment execution.
- Added linked theorem/corollary panel descriptions and controls for:
  - selecting `N`,
  - selecting time `t`,
  - switching particle vs limit path-cloud views,
  - inspecting DGM kernels/discretizations,
  - comparing fixed-time empirical laws,
  - viewing discrepancy and probability convergence curves.
- Migration note: `docs/interface_contracts.md` now includes `DashboardManifest`,
  `DashboardDataBundle`, `load_dashboard_bundle(...)`, and `create_dash_app(...)`.
- Added validation appendix artifacts for reproducible theorem-facing diagnostics:
  - `notebooks/01_flagship_validation.ipynb`
  - `docs/validation_protocol.md`
- Implemented a two-scale validation notebook workflow:
  - tiny sanity case (pipeline smoke test + deterministic seed reproducibility check),
  - medium flagship-like case (multi-`N` discrepancy and probability diagnostics).
- Added key figure generation cells and mathematical interpretation notes covering:
  - continuum-vs-discrete DGM kernel/matrix views,
  - path-space and fixed-time discrepancy-vs-`N` curves,
  - empirical exceedance probability curves `P(D_N > epsilon)`,
  - test-function-level discrepancy decomposition.
- Added explicit documentation separating:
  - theorem level (infinite-dimensional path space),
  - Galerkin-truncated numerical surrogate level,
  - empirical diagnostics level used in practice.
- Documented what checks are theorem-aligned proxies vs heuristic,
  and recorded limitations due to truncation, discretization, finite Picard iteration,
  and finite Monte Carlo sampling.
- Added end-to-end visualization artifact generator:
  - `src/experiments/visualization_pipeline.py`
  - `tests/test_visualization_pipeline.py`
- Implemented a minimal CLI path that exports all dashboard-required JSON files:
  - config snapshot,
  - convergence study result,
  - per-`N` particle payloads (`particle_n*.json`),
  - per-`N` averaged-limit payloads (`limit_n*.json`),
  - `dashboard_manifest.json`.
- Added static figure batch export in the same pipeline for:
  - DGM kernels/discretizations,
  - path-space discrepancy-vs-`N`,
  - path-space exceedance probability-vs-`N`.
- Updated run docs in `README.md` and `docs/dashboard_usage.md` so visualization can be launched from a single artifact-generation command followed by `app.py`.
