# Task Tracker

## 2026-04-08

- [x] Expand README with richer setup and workflow documentation.
  - Add installation guidance for base, dev, and visualization extras.
  - Document the artifact-generation pipeline, dashboard launch flow, and output files.
  - Add repository layout, testing commands, and documentation map sections.

## 2026-03-31

- [x] Add end-to-end visualization artifact runner and run commands.
  - Add a minimal CLI/module that generates dashboard JSON inputs and static figures from the flagship config.
  - Validate install/run/dashboard commands from a clean terminal flow and document the exact steps.

- [x] Create flagship validation notebook and reproducibility protocol draft.
  - Add `notebooks/01_flagship_validation.ipynb` with sanity + medium validation runs and theorem-linked figure interpretation.
  - Add `docs/validation_protocol.md` with theorem-aligned checks, heuristic diagnostics, and numerical limitations.
  - Update `docs/progress_log.md` with completion notes.

- [x] Implement theorem-facing observables and discrepancy estimators.
  - Added path-space and fixed-time bounded test-function banks.
  - Added path-space and fixed-time empirical expectation-gap diagnostics.
  - Added discrepancy unit tests and interface/progress documentation updates.
- [x] Implement outer convergence-in-probability experiment layer.
  - Add single-trial orchestration for particle vs independent-process discrepancy diagnostics.
  - Add N-sweep and outer-trial probability estimator pipeline.
  - Add serializable result structures, tests, and interface/progress updates.
- [x] Implement visualization-ready cloud embeddings and data preparation layer.
  - Added low-dimensional deterministic PCA embedding and UMAP-ready preprocessing utilities.
  - Added comparison-ready cloud feature structures for particle paths, averaged limits, and fixed-time state samples.
  - Added dedicated embedding/data-prep tests and interface/progress documentation updates.
- [x] Implement publication-quality static figure generation.
  - Added `src/visuals/figures_static.py` with separated data-prep and plotting APIs.
  - Added static figures for DGM kernels/matrices, modal-field views, cloud comparisons, discrepancy-vs-N, and probability-vs-N.
  - Added lightweight synthetic tests and updated interface/progress documentation.
- [x] Implement interactive dashboard for flagship simulation outputs.
  - Added file-backed Dash app scaffolding in `src/visuals/dashboard.py` and top-level `app.py`.
  - Added panelized views for DGM kernels/discretizations, path-cloud embeddings, fixed-time empirical laws, and convergence curves.
  - Added usage docs/tests and updated interface/progress documentation.

## Discovered During Work

- None.
![1774976320689](image/TASK/1774976320689.png)![1774976365553](image/TASK/1774976365553.png)![1774976366903](image/TASK/1774976366903.png)