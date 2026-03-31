# Model Specification

This document states the numerical model for the flagship experiment.

## 1) State Space and Linear Operator

We work on the Hilbert space:

\[
H = L^2([0, 1]).
\]

The linear generator is:

\[
\mathcal{L} = \nu \Delta - \kappa I,
\]

with homogeneous boundary conditions consistent with the chosen spectral basis.
Let \(\{e_k\}_{k \ge 1}\) be an orthonormal eigenbasis of \(\mathcal{L}\), with eigenvalues \(\lambda_k\).

## 2) Galerkin Truncation

For a fixed mode count \(K\), approximate each process by:

\[
X_t(\cdot) \approx \sum_{k=1}^{K} x_k(t) e_k(\cdot).
\]

Thus dynamics are simulated in \(\mathbb{R}^K\), with linear semigroup factor
\(\exp(\lambda_k \Delta t)\) used by exponential Euler.

## 3) Particle System Dynamics

For particles \(i = 1, \dots, N\), each with label \(\alpha_i \in [0,1]\),
the truncated modal state \(X_t^{i,N} \in \mathbb{R}^K\) solves:

\[
dX_t^{i,N}
= \left[\Lambda X_t^{i,N}
+ \frac{1}{N}\sum_{j=1}^{N} A^N_{ij} \, b\!\left(X_t^{i,N}, X_t^{j,N}\right)\right]dt
+ \left[\frac{1}{N}\sum_{j=1}^{N} \widehat{A}^N_{ij} \, \sigma\!\left(X_t^{i,N}, X_t^{j,N}\right)\right] dB_t^i,
\]

where:

- \(\Lambda = \mathrm{diag}(\lambda_1,\dots,\lambda_K)\),
- \(A^N\) and \(\widehat{A}^N\) are DGM discretizations,
- \(B^i\) are independent Brownian drivers (dimension chosen consistently with \(\sigma\)).

### 3.1) Flagship Pairwise Interaction Choice in Modal Coordinates

For the current flagship implementation, pairwise interactions are componentwise
in the retained modal basis and use bounded globally-Lipschitz saturations:

\[
g_k(x,y)
= a_g w_k \tanh\!\left(c_g \frac{y_k-x_k}{s_g}\right),
\]

\[
h_k(x,y)
= w_k \left(
b_h + a_h \frac{1+\tanh\!\left(c_h \frac{x_k+y_k}{s_h}\right)}{2}
\right),
\]

with:

- \(w_k = \exp(-\rho (k-1))\), \(\rho \ge 0\) (mode attenuation),
- \(a_g \ge 0\), \(s_g > 0\), \(c_g > 0\) (drift interaction parameters),
- \(b_h \ge 0\), \(a_h \ge 0\), \(s_h > 0\), \(c_h > 0\) (diffusion interaction parameters).

Hence:

- \(|g_k(x,y)| \le a_g w_k\),
- \(b_h w_k \le h_k(x,y) \le (b_h+a_h) w_k\),
- both maps are globally Lipschitz (bounded \(\tanh'\)).

Implementation note:

- \(h(x,y)\) returns **diagonal modal diffusion coefficients** in \(\mathbb{R}^K\),
  not a full \(K \times K\) diffusion matrix.

## 4) DGM Kernel Discretization

Given deterministic kernels \(W, \widehat{W} : [0,1]^2 \to \mathbb{R}\), we use a deterministic
uniform label partition
\[
C_i^N = \left((i-1)/N,\, i/N\right], \quad i=1,\dots,N,
\]
with representative midpoint labels
\[
\alpha_i^N = (i-0.5)/N.
\]

The default matrix discretization used in code is midpoint sampling:
\[
A^N_{ij} = W(\alpha_i^N,\alpha_j^N), \quad
\widehat{A}^N_{ij} = \widehat{W}(\alpha_i^N,\alpha_j^N).
\]

When a quadrature-weighted matrix form is needed, uniform weights are applied explicitly:
\[
A^{N,\mathrm{w}}_{ij} = \frac{1}{N}A^N_{ij}, \quad
\widehat{A}^{N,\mathrm{w}}_{ij} = \frac{1}{N}\widehat{A}^N_{ij}.
\]

This keeps the unweighted matrix convention compatible with the particle-system summation term
\(\frac{1}{N}\sum_{j=1}^N (\cdot)\).

## 5) Independent-Process Approximation

For each continuum label \(\alpha \in [0,1]\), the limit family \(Y_t^\alpha\) satisfies:

\[
dY_t^\alpha
= \left[\Lambda Y_t^\alpha
+ \int_0^1 W(\alpha,\beta)\,\mathbb{E}\!\left[b\!\left(Y_t^\alpha,\widetilde{Y}_t^\beta\right)\right]d\beta\right]dt
+ \left[\int_0^1 \widehat{W}(\alpha,\beta)\,\mathbb{E}\!\left[\sigma\!\left(Y_t^\alpha,\widetilde{Y}_t^\beta\right)\right]d\beta\right] dB_t^\alpha.
\]

Numerically:

1. Discretize labels by \(\alpha_m\), \(m=1,\dots,M\).
2. Represent laws through empirical summaries (at least means and selected second-order moments).
3. Apply Picard iteration on these summaries:
   - start from an initial law-family guess,
   - solve decoupled labelwise dynamics under current summaries,
   - update summaries and repeat until tolerance.

### 5.1) Exact Implemented Picard Scheme

The implemented solver in `src/solvers/picard_limit.py` uses:

- midpoint label grid
  \[
  \alpha_m = \frac{m-0.5}{M}, \quad m=1,\dots,M,
  \]
- replica-indexed empirical paths
  \[
  Y^{(q)}_{r,m,n} \in \mathbb{R}^K,
  \]
  with replica index \(r=1,\dots,R\), label index \(m=1,\dots,M\),
  and time index \(n=0,\dots,N_t\).

The numerical approximation of each law \(\mu_{\alpha_m}^{(q)}(t_n)\) is the empirical measure
\[
\mu_{\alpha_m}^{(q),R}(t_n)
\approx \frac{1}{R}\sum_{r=1}^{R}\delta_{Y^{(q)}_{r,m,n}}.
\]

For a fixed state \(x \in \mathbb{R}^K\), beta-index \(j\), and time \(t_n\), the empirical
conditional expectations used in coefficients are:
\[
\widehat{\mathbb{E}}_{q}[g(x, Y^{\beta_j}_{t_n})]
:= \frac{1}{R}\sum_{r=1}^{R} g\!\left(x, Y^{(q)}_{r,j,n}\right),
\]
\[
\widehat{\mathbb{E}}_{q}[h(x, Y^{\beta_j}_{t_n})]
:= \frac{1}{R}\sum_{r=1}^{R} h\!\left(x, Y^{(q)}_{r,j,n}\right).
\]

Coefficient integrals are approximated by quadrature over the label family:
\[
F^{(q)}_{m,n}(x)
= \sum_{j=1}^{M} w_j\,W(\alpha_m,\beta_j)\,
\widehat{\mathbb{E}}_{q}[g(x, Y^{\beta_j}_{t_n})],
\]
\[
G^{(q)}_{m,n}(x)
= \sum_{j=1}^{M} w_j\,\widehat{W}(\alpha_m,\beta_j)\,
\widehat{\mathbb{E}}_{q}[h(x, Y^{\beta_j}_{t_n})],
\]
with default uniform weights \(w_j=1/M\) (custom quadrature weights are supported).

Given Brownian increments \(\Delta B_{n,r,m}\), one Picard simulation step is:
\[
Y^{(q+1)}_{r,m,n+1}
= e^{\Lambda\Delta t}Y^{(q+1)}_{r,m,n}
+ \Phi_1(\Lambda,\Delta t)\,F^{(q)}_{m,n}\!\left(Y^{(q+1)}_{r,m,n}\right)
+ e^{\Lambda\Delta t}\,G^{(q)}_{m,n}\!\left(Y^{(q+1)}_{r,m,n}\right)\odot \Delta B_{n,r,m}.
\]

Stopping criterion in the implementation is based on iterate-to-iterate empirical mean change:
\[
\Delta_q
= \max_{m,n,k}
\left|
\frac{1}{R}\sum_{r=1}^{R}Y^{(q+1)}_{r,m,n,k}
-\frac{1}{R}\sum_{r=1}^{R}Y^{(q)}_{r,m,n,k}
\right|.
\]
Terminate when \(\Delta_q \le \texttt{tolerance}\), or after `max_iterations`.

## 6) Time Integration

Default scheme is semigroup-aware exponential Euler in modal coordinates:

\[
X_{n+1} = e^{\Lambda \Delta t} X_n
+ \Phi_1(\Lambda,\Delta t)\,F_n \Delta t
+ e^{\Lambda \Delta t} G_n \Delta W_n,
\]

with \(F_n\) and \(G_n\) from drift/diffusion interactions at step \(n\), and
\(\Phi_1(z,\Delta t) = (e^{z\Delta t}-1)/(z\Delta t)\) interpreted componentwise.
A semi-implicit equivalent is acceptable only with explicit stability justification.

## 7) Observables and Diagnostics

We track:

1. **Path-space weak proxy**:
   compare empirical averages of bounded-Lipschitz test functionals \(\varphi\) on trajectories,
   \[
   \sup_{\varphi \in \mathcal{F}_{BL}^{proxy}}
   \left| \frac{1}{N}\sum_{i=1}^N \varphi(X_{\cdot}^{i,N})
   - \frac{1}{M}\sum_{m=1}^M \varphi(Y_{\cdot}^{\alpha_m}) \right|.
   \]
2. **Fixed-time empirical proxy**:
   same idea at selected times \(t_\ell\), comparing empirical modal laws.
3. **Convergence in probability**:
   over repeated trials \(r\), estimate
   \[
   \mathbb{P}\!\left(D_N > \varepsilon\right)
   \approx \frac{1}{R}\sum_{r=1}^{R}\mathbf{1}\{D_N^{(r)} > \varepsilon\},
   \]
   for distance proxies \(D_N\) and thresholds \(\varepsilon\).

These are numerical proxies for weak convergence statements, not exact metric evaluations.
