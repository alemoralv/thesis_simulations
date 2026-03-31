# Project Contract

This document defines the binding assumptions and engineering rules for this repository.

## 1) Fixed Modeling Assumptions

Unless a later instruction explicitly overrides them, the following are fixed:

1. Hilbert space is `H = L^2([0, 1])`.
2. Linear generator is `L = nu * Laplacian - kappa * I`.
3. Numerics use a spectral Galerkin truncation with `K` modes.
4. Time integration is semigroup-aware exponential Euler (or a clearly justified semi-implicit equivalent).
5. DGM kernels are deterministic `W(alpha, beta)` and `What(alpha, beta)`, discretized by quadrature into `A^N` and `Ahat^N`.
6. Continuum approximation uses label discretization `alpha_m`.
7. Independent-process approximation is solved by Picard iteration over law summaries.
8. Diagnostics include path-space weak convergence proxies, fixed-time empirical convergence, and convergence-in-probability estimates over repeated trials.

## 2) Interface Stability Rule

Do not silently change interfaces.

- Any signature, return type, or data-schema change must be accompanied by:
  - An update to `docs/interface_contracts.md`.
  - A short migration note in `docs/progress_log.md`.
  - Corresponding test updates.
- Backward-incompatible changes should be explicit and justified in writing.

## 3) Coding Standards

- Python-first, typed, and modular implementation.
- Use explicit dataclasses or pydantic models for configuration and structured results.
- Prefer pure functions for numerics and diagnostics where practical.
- Keep source files focused and small; split by responsibility.
- Make randomness reproducible by passing explicit RNG objects or seeds.

## 4) Validation and Testing Expectations

- Every new module should add unit tests in `tests/` with:
  - Expected case.
  - Edge case.
  - Failure case.
- Numerical routines must document stability assumptions and tolerance choices.
- Diagnostics must state the exact proxy definition used.

## 5) Documentation Duties

- Keep `docs/model_spec.md` aligned with implemented equations and discretizations.
- Keep `README.md` aligned with the actual folder and execution flow.
- Record meaningful milestones and interface updates in `docs/progress_log.md`.
