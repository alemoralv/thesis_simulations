# Validation Protocol (Reproducibility Appendix Draft)

This document defines what the current numerical validation stack can certify, what remains heuristic, and what limitations are unavoidable under truncation, discretization, and finite sampling.

## 1) Three Explicit Layers

### 1.1 Theorem Layer (Infinite-Dimensional Path Space)

The target statement is formulated for stochastic processes on an infinite-dimensional Hilbert path space (with associated weak/topological notions of convergence in law and fixed-time marginals). This layer is analytical and not directly simulated.

### 1.2 Numerical Surrogate Layer (Galerkin + Discretizations)

The implemented model is a finite-dimensional approximation with:

- modal truncation to `K` coordinates;
- finite label-grid approximation for continuum labels (`M` points);
- DGM kernel discretization into matrices (`A^N`, `Ahat^N`);
- fixed time step `dt` and finite horizon `T`;
- finite Picard iterations for the independent-process solver.

All computed quantities are statements about this surrogate.

### 1.3 Empirical Diagnostics Layer (Practical Checks)

The code evaluates finite-sample diagnostics:

- path-space test-function expectation gaps;
- fixed-time test-function expectation gaps;
- empirical exceedance probabilities `P(D_N > epsilon)` across outer trials.

These are data-driven proxies and do not replace theorem proofs.

## 2) Numerical Checks that Correspond to Theorem Targets

The following checks align directly with theorem-facing quantities (at the surrogate level):

1. **Path-space weak proxy (bounded test bank).**
   For a finite test family `Phi_j`, estimate
   `|E[Phi_j(X^N)] - E[Phi_j(Y)]|`,
   then aggregate by `max`, mean, and quantiles across tests.
2. **Fixed-time weak proxy (bounded test bank).**
   At selected diagnostic times `t_l`, estimate
   `|E[varphi_j(X_t^N)] - E[varphi_j(Y_t)]|`
   for finite test family `varphi_j`.
3. **Convergence-in-probability proxy.**
   Over outer trials, estimate
   `P(D_N > epsilon)` for discrepancy statistic `D_N`.
   This is the direct empirical analogue of probability-tail convergence targets.
4. **Seed reproducibility checks.**
   Deterministic reruns with the same seeds should reproduce trial-level outputs exactly; this validates computational reproducibility of the empirical estimator.

## 3) What is Heuristic (Useful but Non-Certifying)

The following are informative diagnostics but are not theorem-level certifications:

- Visual trend "discrepancy decreases as `N` increases" over a small `N` set.
- Apparent linear/nonlinear slope behavior in log-log style plots without asymptotic regime verification.
- Qualitative cloud-shape similarity in embedded projections.
- Stability under modest parameter perturbations when no formal robustness theorem is proved.
- Agreement on a limited finite test bank (coverage is necessarily incomplete over all bounded-Lipschitz tests).

## 4) Limitations and Residual Error Sources

### 4.1 Truncation (Finite `K`)

- The theorem is infinite-dimensional; truncation projects to a finite modal subspace.
- High-mode effects are omitted; mismatch can persist if mass/energy leaks to unresolved modes.
- Any conclusion is conditional on the chosen `K`.

### 4.2 Label Discretization and Kernel Approximation (Finite `M`, `N`)

- Continuum kernel integrals are replaced by finite quadrature sums.
- Matrix approximants `A^N`, `Ahat^N` introduce discretization error relative to `W`, `What`.
- Finite `M` in the limit solver can bias effective coefficients in Picard updates.

### 4.3 Time Discretization (Finite `dt`)

- Exponential Euler induces numerical integration error.
- Fixed-time diagnostics inherit this discretization bias.
- Potential interaction between stiffness and `dt` can distort path statistics.

### 4.4 Finite Picard Iteration

- The independent-process surrogate is solved approximately.
- Stopping at finite tolerance leaves residual fixed-point error.
- Non-convergence within iteration budget weakens interpretation of discrepancy gaps.

### 4.5 Finite Monte Carlo Sampling (`R`, `S`)

- Expectation estimates use finite replicas and finite outer trials.
- Probability curves are binomial estimators with substantial uncertainty for small `S`.
- Tail events (`D_N > epsilon`) can be under- or over-estimated in small samples.

## 5) Minimum Reporting Standard for Reproducibility

Each validation run should report:

- full config (`K`, `N_list`, `M`, `dt`, `T`, Picard controls, seeds);
- discrepancy summaries (path-space and fixed-time) by `N`;
- exceedance-probability curves for declared `epsilon` values;
- explicit statement that results concern the Galerkin-truncated surrogate, not direct proof in infinite-dimensional path space;
- known limitations from Section 4.

## 6) Interpretation Policy

- Treat empirical diagnostics as **evidence consistency checks** with theorem predictions.
- Do not claim theorem verification from finite simulations alone.
- Use these diagnostics to detect implementation errors, numerical instability, and non-asymptotic behavior before any stronger scientific claims.
