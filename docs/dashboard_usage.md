# Dashboard Usage

This project now includes an interactive dashboard for inspecting flagship
simulation outputs from **saved files only**.

## Why Plotly Dash

The dashboard uses Plotly Dash (instead of Panel) because:

- It provides direct, low-friction integration with Plotly figures used for
  interactive heatmaps, scatter clouds, and convergence curves.
- Its callback model is simple for a thin controller layer that reads existing
  serialized artifacts and updates figures without adding compute-heavy logic.
- It is easy to run locally as a single Python entry point (`app.py`).

## Required Inputs

Create a JSON manifest file, for example
`outputs/flagship/dashboard_manifest.json`:

```json
{
  "config_path": "config/flagship_config.json",
  "study_path": "outputs/flagship/convergence_study.json",
  "particle_by_n": {
    "64": "outputs/flagship/particle_n64.json",
    "128": "outputs/flagship/particle_n128.json"
  },
  "limit_by_n": {
    "64": "outputs/flagship/limit_n64.json",
    "128": "outputs/flagship/limit_n128.json"
  },
  "theorem_reference": "Theorem (mean-field weak convergence proxy, model spec Section 7).",
  "corollary_reference": "Corollary (convergence in probability across N, model spec Section 7)."
}
```

Expected payload shapes:

- `particle_n*.json`:
  - `time_grid`: `(T,)`
  - `modal_paths`: `(T, N, K)`
  - optional `metadata`
- `limit_n*.json`:
  - `time_grid`: `(T,)`
  - `modal_paths`: `(S, T, K)`
  - optional `source_num_labels`
- `convergence_study.json`:
  - same schema as `ConvergenceStudyResult.as_dict()`

## Run

Install visualization dependencies:

```bash
pip install -e ".[viz]"
```

Generate the required manifest + payload files (and static figures) with:

```bash
python -m src.experiments.visualization_pipeline
```

Start dashboard:

```bash
python app.py --manifest outputs/flagship/dashboard_manifest.json --host 127.0.0.1 --port 8050
```

Then open `http://127.0.0.1:8050`.

## Available Panels

- DGM kernels and finite-`N` discretizations (`W`, `What`, `A^N`, `Ahat^N`).
- Path-cloud embeddings with particle/limit view switch.
- Fixed-time empirical law comparison (histogram overlay).
- Discrepancy-vs-`N` and probability-vs-`N` convergence curves.

Controls:

- Particle size `N`.
- Time index `t` (mapped to saved time grid).
- Path-cloud source view (particle or limit).
- Probability threshold `epsilon`.

## Design Constraint

The dashboard is intentionally thin:

- It never triggers `run_trial(...)` or `run_convergence_study(...)`.
- It only reads serialized result files and calls existing visualization
  preparation utilities.
