# Core Project Audit, Bug Fixes & Mathematical Analysis of Silent Errors (`kr_gating_threshold`)

> **Scope & Purpose**
> This document records the line-by-line engineering, mathematical, memory, and data-leakage audit of the **core `kr_gating_threshold` project itself** (`src/gates.py`, `src/benchmarks.py`, `src/kmc.py`, `src/exp_real_and_ode.py`, `src/exp_neural_v2.py`, and `THEORY.md`), together with every fix applied directly to the codebase, before-vs-after empirical measurements, the production `SilentErrorGuard` API, and the complete 6-class taxonomy of silent errors.

---

## 1. Complete Defect Ledger: 11 Real Bugs, Data Leaks, Math Errors & Memory Bottlenecks Found and Fixed

Every defect below was discovered by reading the actual project files line by line (not by benchmarking external side-tools) and has been **fixed directly in the core source files** and locked down with automated regression tests in [`tests/test_core_invariants.py`](tests/test_core_invariants.py).

| ID | File & Line (Before Fix) | Defect Type | What Was Actually Wrong | Exact Fix Applied | Verified Impact (Before $\to$ After) |
|---|---|---|---|---|---|
| **BUG-01** | `src/exp_real_and_ode.py:452,502,516` | **Data Leakage (Critical)** | `run_n4b_diabetes` standardized on the full dataset (incl. OOD high-BMI patients) AND resampled `X_low_test = X_ref` directly from calibration anchors, giving low-BMI test points exact distance `0.0` to `X_ref`. | Strict 3-way disjoint split (`tr_idx` / `ref_idx` / `te_low_idx`) + standardization fit strictly on `tr_idx` only. | Exposed that old `Subspace-KMC-3Way` on `C1-BMI` was artificially inflated by +33% (`+0.0387 -> +0.0291`); leak-free `Audited-Subspace-KMC` holds `+0.0263` (`C1`) and improves to `+0.0137` (`C2`). |
| **BUG-02** | `src/exp_real_and_ode.py:159,352,511`, `src/exp_neural_v2.py:129,301` | **Non-Determinism** | Used Python's `hash(scen)` inside `np.random.default_rng(...)`, which changes across processes via `PYTHONHASHSEED`. | Replaced with deterministic `zlib.crc32(scen.encode())`. | 100% reproducible seeds across fresh Python runs. |
| **BUG-03** | `src/benchmarks.py:93` | **Silent Math Bug** | `LinearNullspace.L_y` was set to `3.0 + 0.6*beta = 4.8`, underestimating the true operator norm $\max(3 + \beta/(4w), \sqrt{1+\kappa^2}) = \mathbf{5.5}$ by 13%. | Fixed to exact `max(3.0 + beta/(4*w), sqrt(1 + kappa_calib**2))`. | Near the sigmoid transition $x_1\in[1.2,1.8]$, invalid certificates dropped from **`21.90%` (max viol. `0.287`) $\to$ `0.00%`**. |
| **BUG-04** | `src/benchmarks.py:177` | **Silent 3× Chain-Rule Bug** | `OffsetSwitch.jac` multiplied `_dsmoothstep((x-1)/2)` by `1.5` instead of `0.5` (3× too large on `[1, 3]`), inflating LLC on E5. | Fixed chain-rule factor to `0.5`. | Connector $\sup|f'|$ error dropped from **`7.50` (`10.20` vs true `3.38`) $\to$ `1.88e-6`**. |
| **BUG-05** | `src/benchmarks.py:271` | **Crash Bug** | `SCENARIOS["E1"]` called `LinearNullspace(kappa_aligned=True)` (non-existent kwarg $\to$ `TypeError`). | Fixed to `LinearNullspace(kappa_calib=0.0)`. | `SCENARIOS["E1"]()` instantiates cleanly. |
| **BUG-06** | `src/benchmarks.py:48-54` | **Crash Bug** | `Scenario.path_sup` hardcoded `.reshape(-1, 1)` and crashed on any $d > 1$ scenario. | Generalized to arbitrary `(n, d)` segments. | Works on both $d=1$ and $d>1$ scenarios. |
| **BUG-07** | `src/kmc.py:365-390` | **Silent Soundness Loophole ($m > 1$)** | `_ball_extrema_nd_single` used an uncertified 72-angle circle grid (`5°` spacing), which produces an *inner* approximation and silently underestimates worst-case regret when $f,s$ lie near the sphere boundary. | Added exact critical angles $\{0,\pi,\theta_s,\theta_s+\pi\}$ + certified triangle-inequality outer margin $\delta_{\rm arc} = 2R\sin(\Delta\theta/4)$ (**Proposition 12.1**, Z3-proved). | Across 120,000 adversarial balls ($m\in\{2,4,10\}$), soundness violations dropped from **`98.85%–100.0%` (max regret underest. `0.636`) $\to$ `0.00%`**. |
| **BUG-08** | `src/kmc.py:141-208,431,616`, `src/gates.py:63` | **$O(n\cdot n_{\rm ref})$ RAM Explosion** | `batch_size=512` was a dead unused parameter; `kmc_interval_1d`, `advantage_extrema_nd`, `_check_prior_violation`, and `cost_local` materialized full dense `(n, n_ref)` or `(na, nb, d)` arrays (~11.4 GB RAM at $50\text{k}\times 10\text{k}$ $\to$ OOM). | Implemented exact query-batch chunking (`O(batch_size * n_ref)` RAM) + `cKDTree` $O(n\log n_{\rm ref})$ acceleration for `m > 1` + chunked `cost_local`. | At $n=50{,}000 \times n_{\rm ref}=10{,}000$: Peak RAM dropped from **11,444 MB $\to$ `78.9 MB` (`145×` less, `3.07 s`)** for $m=1$ and **`30.7 MB` (`373×` less, `6.17 s`)** for $m=5$, bit-for-bit identical. |
| **BUG-09** | `src/kmc.py:536-588,680,939` | **Post-Selection Martingale Leakage & Shape/Dedup Bugs** | Reusing `probe_idx` inside the Ville martingale $K_t^\pm$ *after* conditioning on `probe_idx` falsifying the prior breaks the supermartingale property under noise (**Theorem 10**); duplicate `pre_probed_idx` double-counted martingale steps; 1D/2D `Y` concat crashed `Auto-v2`; no validation of `alpha <= 0` or negative/NaN errors. | Added sample-split default `reuse_probe_in_martingale=False` (runs fresh $K_t^\pm$ on unseen complement while keeping checked decisions on probes), deduplicated `pre_probed_idx`, normalized `Y` shapes, added strict input validation. | At the noisy null boundary ($\mathbb E[Z]\approx 0$, 6,000 streams): conditional Type-I dropped from **`3.83%` (violates nominal $\delta/2=2.5\%$!) $\to$ `0.00%`**. At $\mathbb E[Z]=+0.01$: **`2.49% -> 0.25%`** (10× reduction). |
| **BUG-10** | `src/gates.py:20-41,145-185` | **Numerical Bias & Silent NaNs** | `w1_1d` used biased 20k-quantile approximation for unequal lengths; `w1_nd` failed to route `(n,1)` arrays to 1D $W_1$ (running $O(n^3)$ LP!); `evaluate` & `auc_score` propagated `NaN`/negative errors silently. | Exact `scipy.stats.wasserstein_distance`, `(n,1)` 1D fast-path, `NaN`-safe `auc_score`, explicit `ValueError` checks. | Exact 1D $W_1$ to `< 1e-14`; zero silent `NaN` corruption. |
| **BUG-11** | `THEORY.md:95,103` | **Math Constant Discrepancy** | Proposition 1.2 stated jump modulus $2J\sqrt{p_\Gamma r}$ while its proof derived $\sqrt{2}J\sqrt{p_\Gamma r}$ (stray factor of 2 in one-sided vs two-sided slab). | Corrected statement and one-sided slab integral $\frac{1}{2}p_\Gamma R^2 = r \implies \sqrt{2}\,J\sqrt{p_\Gamma r}$. | Statement and proof now match identically. |

![Core Audit Fixes: Ball Soundness, Theorem 10 Post-Selection Bias, and Memory Scaling](figures/fig16_audit_bugs_and_memory.png)

---

## 2. Production `SilentErrorGuard` & Complete 6-Class Silent-Error Analysis

To turn the core theory into a directly usable, zero-leakage software component, we added **`SilentErrorGuard`** directly into [`src/kmc.py`](src/kmc.py). Its streaming interface `guard.gate_stream(X, F, S, oracle_fn)` **never receives unqueried ground-truth labels** — it calls `oracle_fn(idx)` exclusively on the exact probed/checked indices (verified in `tests/test_core_invariants.py`: `queried_indices == checked_indices`).

### Quantitative Stress Test Across All 6 Classes of Silent Errors (20–50 Seeds)

| Silent-Error Class | Mechanism | `AlwaysOn` | `Unsup-W1` | `Sens-sec` ($W_{1,c}$) | **`SilentErrorGuard` (Ours)** | Oracle | Check Rate | What Happened |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **SE-1: Nullspace Misalignment** (`E2`, $d=4, m=2$) | Drift along $\ker J_f$, target depends on it | `-0.3605` | `0.0000` | **`-0.3605`** *(blind!)* | **`-0.0021`** | `0.0000` | `4.1%` | Caught via fresh-start Ville audit; `Sens-sec` completely blind |
| **SE-2: Flat-Grad Extrapolation** (`E4`, ReLU escape) | Constant $\nabla f$ outside support | `+0.5736` | `0.0000` | `+0.0586` | **`+0.5720`** | `+0.5765` | `3.6%` | **99.2% of Oracle** via per-sample `KMC-3Way` (zero $\nabla f$ needed) |
| **SE-3: Disconnected Offset Switch** (`E5`, unsampled bridge) | Constant offset after unsampled ramp | `+0.1550` | `0.0000` | `0.0000` | **`+0.3493`** | `+0.3503` | `2.0%` | **99.7% of Oracle**; certifies free Reject on shifted region |
| **SE-4: Global Target Switch** (`E6`, $W_1=W_{1,c}=0$) | Target bifurcates at identical $p(x)$ | `-0.1270` | **`-0.1207`** *(blind!)* | **`-0.1270`** *(blind!)* | **`-0.0036`** | `0.0000` | `7.3%` | **100% Active Prior Falsification** + Ville shutdown |
| **SE-5: Localized Island** (`E8`, mass $w\in[2\%,35\%]$, 50 seeds) | Target breaks only on tiny $w$-mass island | — | blind | blind | Matches theory $1-(1-w)^{m_0}$ | — | — | Exact fundamental limit: $m_0=16 \implies$ `32%` detect at $w=2\%$, `84%` at $w=10\%$, `100%` at $w=35\%$ (`m_0=32`: `86%` at $w=5\%$, `100%` at $w=20\%$) |
| **SE-6: Gate-Internal Silent Errors** | $m>1$ grid loophole, post-selection martingale leakage, $\hat L_y$ underestimation, $O(n^2)$ OOM | — | — | — | **All 4 eliminated** | — | — | Prop. 12.1 (`0.00%` viol.), Thm. 10 (`0.00%` cond. Type-I), `78.9 MB` at 50k×10k |

![Silent-Error Taxonomy & SE-5 Fundamental Detection Limit](figures/fig17_silent_error_taxonomy.png)

---

## 3. Verification & Regression Commands

```bash
# 1. Automated core invariant, bug-fix, memory, zero-leakage & Z3 soundness tests (~5 s)
.venv12/bin/python tests/test_core_invariants.py
.venv_sym/bin/python tests/test_core_invariants.py

# 2. Full deep silent-error, post-selection, before-vs-after bug impact & 50k memory audit (~55 s)
.venv12/bin/python src/audit_silent_errors.py

# 3. Render core audit & silent-error figures (figures/fig16..17.png)
.venv12/bin/python src/plots_audit.py
```
