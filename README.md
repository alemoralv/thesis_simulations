# Mean-Field Hilbert Simulation with DGMs

This repository hosts a research-grade simulation package for a mean-field limit theorem on a Hilbert space with directed graph measures (DGMs). The flagship experiment targets a Galerkin-truncated stochastic evolution equation on
`H = L^2([0, 1])`, comparing finite-`N` particle systems against a continuum-label independent-process approximation.

## Scientific Objective

Build a reproducible numerical pipeline that:

1. Simulates particle dynamics for `i = 1, ..., N` in truncated modal coordinates.
2. Simulates continuum-label dynamics for `alpha in [0, 1]` via label discretization.
3. Uses DGM kernels `W(alpha, beta)` and `What(alpha, beta)` for drift and diffusion interactions.
4. Solves the independent-process approximation by Picard iteration on law summaries.
5. Computes diagnostics for:
   - Path-space weak convergence proxies.
   - Fixed-time empirical measure convergence.
   - Convergence in probability across repeated trials.

## Fixed Modeling Choices

- State space: `H = L^2([0, 1])`.
- Generator: `L = nu * Delta - kappa * I`, handled spectrally with `K` retained modes.
- Time stepping: semigroup-aware exponential Euler (or a justified semi-implicit equivalent).
- DGM discretization: quadrature-based matrices `A^N` and `Ahat^N`.
- Independent-process solver: Picard iteration over law-family summaries.

See `docs/model_spec.md` for the formal model and `docs/project_contract.md` for non-negotiable assumptions.

## Planned Package Layout

```text
src/
  config/
  basis/
  dgm/
  dynamics/
  solvers/
  observables/
  diagnostics/
  experiments/
  visuals/
  utils/
```

Top-level package files:

- `src/__init__.py`: package metadata and public namespace root.
- `tests/__init__.py`: testing package marker.

## Module Interaction Plan

The architecture is intentionally modular:

- `config` defines typed experiment and model parameters.
- `basis` maps between physical fields and modal coordinates.
- `dgm` discretizes kernels and stores adjacency operators.
- `dynamics` defines finite-`N` and continuum-label SDE operators.
- `solvers` runs time integration and Picard fixed-point loops.
- `observables` computes empirical measures and test-function values.
- `diagnostics` aggregates convergence metrics and confidence summaries.
- `experiments` orchestrates trial sweeps and output artifacts.
- `visuals` prepares serializable embedding/cloud datasets (plotting can consume these later).
- `utils` provides deterministic RNG handling, logging, and I/O helpers.

Data flow should be one-directional whenever possible:
`config -> basis/dgm -> dynamics/solvers -> observables/diagnostics -> visuals/experiments`.

## Interactive Dashboard

An interactive Plotly Dash viewer is available for inspecting serialized
flagship outputs (without re-running experiments live).

- Entry point: `app.py`
- Core module: `src/visuals/dashboard.py`
- Usage guide: `docs/dashboard_usage.md`

Install visualization extras (including Dash/Plotly):

```bash
pip install -e ".[viz]"
```

Generate all visualization artifacts (study JSON, per-`N` particle/limit payloads,
dashboard manifest, and static figures):

```bash
python -m src.experiments.visualization_pipeline
```

Then launch the dashboard:

```bash
python app.py --manifest outputs/flagship/dashboard_manifest.json --host 127.0.0.1 --port 8050
```

## Development Notes

- Keep interfaces typed and stable; update contracts before implementation-breaking edits.
- Prefer small, composable modules with explicit inputs/outputs.
- Add tests in `tests/` mirroring `src/` modules as implementations are introduced.
