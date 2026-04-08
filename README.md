# Mean-Field Hilbert Simulation with DGMs

This repository contains a research-oriented simulation package for studying a
mean-field limit theorem on a Hilbert space with directed graph measures
(DGMs). The flagship workflow targets a Galerkin-truncated stochastic evolution
equation on `H = L^2([0, 1])`, comparing finite-`N` particle systems against a
continuum-label independent-process approximation.

The codebase is designed to support three goals at once:

- mathematically faithful model implementation,
- reproducible numerical experiments,
- inspection-ready outputs for figures, diagnostics, and a local dashboard.

## Scientific Objective

Build a reproducible numerical pipeline that:

1. Simulates particle dynamics for `i = 1, ..., N` in truncated modal coordinates.
2. Simulates continuum-label dynamics for `alpha in [0, 1]` via label discretization.
3. Uses DGM kernels `W(alpha, beta)` and `What(alpha, beta)` for drift and diffusion interactions.
4. Solves the independent-process approximation by Picard iteration on law summaries.
5. Computes diagnostics for:
   - path-space weak convergence proxies,
   - fixed-time empirical measure convergence,
   - convergence in probability across repeated trials.

## Fixed Modeling Choices

- State space: `H = L^2([0, 1])`.
- Generator: `L = nu * Delta - kappa * I`, handled spectrally with `K` retained modes.
- Time stepping: semigroup-aware exponential Euler.
- DGM discretization: quadrature-based matrices `A^N` and `Ahat^N`.
- Independent-process solver: Picard iteration over law-family summaries.
- Output strategy: serialize experiment payloads so diagnostics and dashboards do not need to rerun heavy simulations live.

For the formal mathematical setup, see:

- `docs/model_spec.md`
- `docs/project_contract.md`
- `docs/interface_contracts.md`

## What Is Implemented

The current repository already includes:

- typed experiment configuration models with validation and JSON I/O,
- deterministic kernel families and finite-`N` DGM discretization,
- modal-noise generation and semigroup-aware time stepping,
- finite-`N` particle simulation,
- label-discretized Picard iteration for the independent-process limit,
- theorem-facing discrepancy diagnostics and empirical probability estimates,
- static figure generation and an interactive Dash dashboard,
- unit tests covering the main numerical and serialization layers.

## Repository Layout

```text
src/
  config/        typed configuration schemas, defaults, and I/O
  dgm/           kernel definitions, label grids, and discretization metrics
  dynamics/      particle-system and interaction dynamics
  solvers/       time stepping and Picard fixed-point solvers
  observables/   test functions, law summaries, and feature extraction
  diagnostics/   discrepancy and probability estimators
  experiments/   trial orchestration and artifact-generation entry points
  visuals/       static plots, dashboard loading, and embedding prep
  utils/         RNG and shared utility helpers
tests/           pytest suite mirroring the source modules
docs/            model, contract, dashboard, and validation documentation
notebooks/       reproducibility and validation notebooks
outputs/         generated JSON artifacts and exported figures
app.py           dashboard entry point
```

Data flow is intended to stay mostly one-directional:
`config -> dgm/dynamics/solvers -> observables/diagnostics -> visuals/experiments`.

## Requirements

- Python `3.11+`
- `pip` with editable install support

Core dependencies are declared in `pyproject.toml`. Optional extras are grouped as:

- `dev`: `pytest`, `pytest-cov`, `mypy`, `ruff`
- `viz`: `matplotlib`, `plotly`, `dash`

## Installation

Install the package in editable mode:

```bash
pip install -e .
```

For development tools:

```bash
pip install -e ".[dev]"
```

For visualization and dashboard support:

```bash
pip install -e ".[viz]"
```

For a full local development setup:

```bash
pip install -e ".[dev,viz]"
```

## Quick Start

The simplest end-to-end workflow is:

1. Generate serialized experiment artifacts.
2. Inspect them in the local dashboard.

Generate the default flagship outputs:

```bash
python -m src.experiments.visualization_pipeline
```

This writes files under `outputs/flagship/` by default, including:

- `config_flagship.json`
- `convergence_study.json`
- `particle_n*.json`
- `limit_n*.json`
- `dashboard_manifest.json`
- `artifacts/*.png` for the static figure exports

Start the dashboard against the generated manifest:

```bash
python app.py --manifest outputs/flagship/dashboard_manifest.json --host 127.0.0.1 --port 8050
```

Then open `http://127.0.0.1:8050`.

## Dashboard Overview

The dashboard is intentionally file-backed and thin. It does not rerun
simulations; it only loads serialized artifacts and visualizes them.

- Entry point: `app.py`
- Core module: `src/visuals/dashboard.py`
- Usage guide: `docs/dashboard_usage.md`

Available views include:

- DGM kernels and finite-`N` discretizations,
- path-cloud embeddings for particle and limit ensembles,
- fixed-time empirical law comparisons,
- discrepancy-vs-`N` and probability-vs-`N` convergence curves.

## Generated Output Artifacts

The main artifact generator is `src.experiments.visualization_pipeline`.
Its CLI supports optional overrides:

```bash
python -m src.experiments.visualization_pipeline \
  --output-dir outputs/largeN_quick \
  --n-list 256,512,1024 \
  --epsilons 0.15,0.25,0.35 \
  --base-seed 1234
```

Useful flags:

- `--output-dir`: choose a different artifact root.
- `--n-list`: override particle sizes for the study.
- `--epsilons`: override exceedance thresholds.
- `--trial-index`: choose which outer-trial snapshot is exported for dashboard payloads.
- `--no-static`: skip PNG generation and only write JSON payloads.

The pre-generated files under `outputs/largeN_quick/` are an example of a
lighter-weight run profile with larger `N` values and fewer trials.

## Running With a Custom Configuration

The artifact pipeline also exposes a Python API if you want to build a config in
code instead of using only the default baseline:

```python
from src.config.defaults import get_default_config
from src.experiments.visualization_pipeline import generate_visualization_artifacts

cfg = get_default_config()
cfg.particle_system.N_list = [128, 256, 512]
cfg.diagnostics.output_directory = "outputs/custom_run"
cfg.diagnostics.artifacts_directory = "outputs/custom_run/artifacts"

generate_visualization_artifacts(
    cfg=cfg,
    epsilons=[0.1, 0.2, 0.3],
    base_seed=20260408,
)
```

If you already have a JSON config file, load it with `src.config.io.load_config`
and pass the resulting `ExperimentConfig` into the same function.

## Testing And Quality Checks

Run the unit tests:

```bash
pytest
```

Run linting:

```bash
ruff check .
```

Run static typing:

```bash
mypy .
```

## Documentation Map

- `docs/model_spec.md`: formal model description.
- `docs/project_contract.md`: non-negotiable modeling and implementation constraints.
- `docs/interface_contracts.md`: public module-level contracts and data shapes.
- `docs/dashboard_usage.md`: dashboard inputs, controls, and manifest format.
- `docs/validation_protocol.md`: theorem-facing validation workflow.
- `docs/progress_log.md`: implementation history.

## Development Notes

- Keep interfaces typed and stable.
- Prefer small, composable modules with explicit inputs and outputs.
- Mirror new source modules with focused tests under `tests/`.
- Treat generated outputs in `outputs/` as artifacts, not hand-edited source files.
