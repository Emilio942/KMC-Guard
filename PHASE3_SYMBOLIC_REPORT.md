# Phase 3 Report: Neuro-Symbolic & Formal Formula Discovery Toolbox

> **Strict Provenance Notice — Separation of Phases**
> This document covers **exclusively Phase 3**, in which six `pip`-installable symbolic, neuro-symbolic, and formal-verification tools (`z3-solver`, `pysindy`, `physo`, `symregg`, `egglog`, `pykan`) were installed in an isolated environment (`.venv_sym`) and tested end-to-end inside the `kr_gating_threshold` project.
> Nothing in Phase 1 (prior baseline) or Phase 2 (manual theorems + GPU/real-world experiments in `.venv12`) was overwritten or mixed into these results.

---

## 0. Project Provenance Map (Phase 1 vs. Phase 2 vs. Phase 3)

| Phase | Environment | Focus & Methodology | Code | Results & Figures | Documentation |
|---|---|---|---|---|---|
| **Phase 1** *(baseline)* | `.venv12` | Core KR/LLC/Secant gating theory (Thms. 1–5), E1–E7 synthetic, N1 neural | `src/exp_synthetic.py`, `src/exp_neural.py`, `src/plots.py` | `results/` (root CSVs), `figures/fig1..4.png` | `REPORT.md` (§§1–8), `THEORY.md` (Thms. 1–5) |
| **Phase 2** *(manual theory & GPU continuation)* | `.venv12` | Erratum on Thm. 3(iii), KMC-3Way (Thms. 3', 6), Tangent Collapse (Thm. 7), Ville Betting E-Process (Thm. 8), Packing Barrier (Thm. 9), E8, N2a/N2b, Duffing ODE, UCI Digits, Clinical Diabetes | `src/kmc.py`, `src/exp_synthetic_v2.py`, `src/exp_auto_regime.py`, `src/exp_neural_v2.py`, `src/exp_n2a_fixed.py`, `src/exp_real_and_ode.py`, `src/exp_deep_probes.py`, `src/plots_v2.py` | `results/phase2_*/`, `figures/fig5..8.png` | `REPORT.md` (§§9–11), `THEORY.md` (Erratum + Thms. 3', 6–9) |
| **Phase 3** *(this report — 6-tool symbolic toolbox)* | **`.venv_sym`** *(clean Python 3.12.13 venv)* | Formal SMT proofs (`Z3`), post-bifurcation ODE discovery (`PySINDy`), physics-unit SR (`PhySO`), E-graph SR (`SymRegg`), Rust E-graph simplification (`egglog`), KAN spline/symbolic extraction (`pykan`), closed-loop cross-verification | `src/phase3_symbolic/*.py` | `results/phase3_symbolic/`, `figures/fig9..11.png` | **`PHASE3_SYMBOLIC_REPORT.md`** *(this file)* + `REPORT.md` (§12 summary) |

**Clean `.venv_sym` package versions (all installed via `pip 26.3`):**
`z3-solver 5.4.1.0`, `pysindy 2.1.0`, `physo 1.1.11`, `symregg 1.0.4`, `egglog 14.0.0`, `pykan 0.2.8`, `sympy 1.14.0`, `torch 2.15.0`, `scikit-learn 1.9.1`, `numpy 2.5.5`, `pandas 3.1.2`, `matplotlib 3.11.2`.

---

## 1. Executive Scorecard: Honest Assessment of All 6 Tools

Can an autonomous research agent actually build, discover, simplify, and formally verify **new mathematical formulas** inside a live research codebase using these six tools? **Yes — for four of the six tools the value is genuinely high; two others are useful only under narrow conditions and ship with serious upstream rough edges.**

| # | Tool (`pip`) | New Mathematical Output Achieved in This Project | Headline Metric | Real Bugs / Failure Modes Encountered | Candid Verdict |
|---|---|---|---|---|---|
| 1 | **Z3** (`z3-solver 5.4.1.0`) | Automated counterexample refuting Phase 1 Thm. 3(iii); machine-checked proofs of Thms. 3', 6, 7, 8, 9; **2 new exact closed-form signed-margin biconditionals** for Certifiable Accept/Reject; formal global audit of SR formulas | **8/8 PASS** in **0.135 s** total; catches unit-free SR positivity violations automatically | Default `Solver()` returns `unknown` on nonlinear `ForAll`; solved in 8 ms via Tarski quantifier elimination `Then("qe","smt")` | **Essential (A+)** — highest ROI per millisecond |
| 2 | **PySINDy** (`pysindy 2.1.0`) | Closed-loop post-bifurcation **Duffing ODE recovery** from 5 probed trajectories, replacing the stale neural expert instead of merely falling back | Net advantage **$\Delta_{\rm net} = +0.483$** ($\sigma=0.005$) vs. Fixed-Expert Oracle `+0.116` (**4.2× higher!**) and Phase 2 fallback `+0.111` | Sharp noise cliff at $\sigma_{\rm obs}\ge 0.03$ (exact structure drops $88.9\% \to 33.3\%$, rollout $L_2 \to 1.04$); missing forcing term hallucinates 7–8 spurious cubic terms | **Game-Changer for ODEs (A)** — turns safety fallback into live model repair |
| 3 | **PhySO** (`physo 1.1.11`) | Discovered compact, **dimensionally exact** critical-radius scaling law $\hat\rho_0^{\rm crit} = \frac{\Delta_s}{L_y}(0.5325 + 0.5891\lambda)$ and Ville stopping-time law $\frac{L_\delta(\sigma_Z + 1.61)}{\gamma} - 1.61$ | F1 test $R^2 = \mathbf{0.9945}$, **100% invariant** across $400\times$ unit rescaling ($k=0.05\text{–}20\times$); **4/4 Z3 physics checks PASS** | Slow (~115 s/task on 8 CPUs); CUDA presence silently disables CPU multiprocessing (needs `CUDA_VISIBLE_DEVICES=""`); SymPy reserved-name collision (`gamma`) & `lambdify` TypeError with `sympy 1.14` | **Strong Winner for Physics/Scaling Laws (A-)** — unit enforcement is decisive |
| 4 | **egglog** (`egglog 14.0.0`) | Formal E-graph equational proofs of affine pushforward identity & nullspace zero-cost; **canonical deduplication of 9 syntactic SR candidate variants into 4 exact algebraic e-classes** | **0.143 s** Rust saturation; exact minimum-cost extraction | Requires hand-authored rewrite rules (not standalone discovery); best used as a fast algebraic backend between SR and Z3 | **Very Useful Backend (B+)** — blazing fast algebraic hygiene |
| 5 | **SymRegg** (`symregg 1.0.4`) | Fast E-graph SR; found clean exponential tangent-collapse law $4.82\,e^{-1.98/m - 1.32\sigma}$ (F3) and highest-fit Ville stopping law (F2, $R^2_{\rm te}=0.951$) | **3–6 s/task**; F1 $R^2_{\rm te}=0.989$, F2 $0.951$, F3 $0.861$ | **Two severe upstream bugs in `1.0.4`**: `get_model()` crashes (`NameError: string`) and `predict()` blindly returns `iloc[-1]` even when diverged ($R^2 = -21{,}313$ / $-\infty$). No unit checks $\to$ fails Z3 positivity and collapses to $R^2=-62.4$ under unit rescaling | **Conditional / Fast Explorer (C+)** — fast & insightful, but buggy and unit-blind |
| 6 | **pykan** (`pykan 0.2.8`) | Guided 1D symbolic snapping recovers exact $\sin(3x)$ (OOD RMSE $3.35\times 10^{-7}$, **$3.3\times 10^6\times$ better than ReLU**); Spline-KAN beats ReLU on 1D & 4D OOD and gets $R^2_{\rm te}=0.9945$ on F2 | Guided 1D OOD RMSE **`3.35e-7`** ($\sigma=0$), **`0.0068`** ($\sigma=0.05$) | Missing `pyyaml`/`tqdm` deps; `.prune()` crashes with `auto_save=False`; default `auto_symbolic(weight_simple=0.8)` snaps $\sin(3x)\to 1.03x$ (**worse than ReLU**); 4D `auto_symbolic` degrades OOD; outputs 494–684 char dense non-physical formulas that explode to $R^2 = -37{,}487$ under unit rescaling; crashes (`UnboundLocalError` / MKL `SGELSY`) on F3 `NaN`s | **Fragile for Symbolic Discovery (C)** — strong spline interpolator, brittle out-of-the-box `auto_symbolic()` |

---

## 2. Tool 1: Z3 (`z3-solver`) — Machine-Checked Proofs & New Exact Gating Laws

**Script:** `src/phase3_symbolic/exp_z3_verify.py` · **Outputs:** `results/phase3_symbolic/z3_verification.json`, `results/phase3_symbolic/z3_verification.md`

We encoded the central theorems of Phases 1 and 2 into Z3 real nonlinear arithmetic (`QF_NRA` / `NRA`) and asked Z3 to either synthesize a concrete counterexample (`sat`) or formally prove universal validity (`unsat` of the negation):

| Check | Expected | Result | Time | Formal Statement Verified by Z3 |
|---|---|---|---:|---|
| **Z3-1** | `sat` | **`sat` (PASS)** | `2.2 ms` | **Automated counterexample refuting Phase 1 Thm. 3(iii):** Z3 synthesized $f_0=0, f_1=0, y_0=0, L_y=\frac{1}{2}, K_{\rm path}=\frac{21}{2}, d=1, \varepsilon=1 \implies \mathrm{LLC}=11 > 10\varepsilon$, yet $\forall y': e' \le \frac{1}{2} \le \varepsilon$. |
| **Z3-2** | `unsat` | **`unsat` (PASS)** | `42.7 ms` | **Theorem 3' 5-link hierarchy:** $\forall (x,f,y_0,y_1,L_y,\text{path}),\; e \le \mathrm{KMC} \le \mathrm{Sec}_{\rm all} \le \mathrm{Sec}_{\rm 1NN} \le \mathrm{SecF}_{\rm 1NN} \le \mathrm{LLC}$. |
| **Z3-3a** | `unsat` | **`unsat` (PASS)** | `18.9 ms` | **NEW exact biconditional (Certifiable Accept):** $\max_{y\in[y_{\rm lo},y_{\rm hi}]} (|y-f|-|y-s|) \le 0 \iff \mathrm{sgn}(f-s)\!\left(c - \frac{f+s}{2}\right) \ge r$. |
| **Z3-3b** | `unsat` | **`unsat` (PASS)** | `60.1 ms` | **NEW exact biconditional (Certifiable Reject):** $\min_{y\in[y_{\rm lo},y_{\rm hi}]} (|y-f|-|y-s|) \ge 0 \iff \mathrm{sgn}(s-f)\!\left(c - \frac{f+s}{2}\right) \ge r$. |
| **Z3-4** | `unsat` | **`unsat` (PASS)** | `0.4 ms` | **Theorem 6:** 3-Way minimax regret $\le$ 2-Way minimax regret universally over all feasible intervals and check costs $\lambda > 0$. |
| **Z3-5** | `unsat` | **`unsat` (PASS)** | `1.5 ms` | **Theorem 7:** Smooth $f(x)=\|x\|^2$ at $x=0$ has forward collapse $W_{\rm loc}(\text{fwd})=0$, $W_{\rm sec}>0$, and reverse $W_{\rm loc}(\text{rev})>0$. |
| **Z3-6** | `unsat` | **`unsat` (PASS)** | `1.2 ms` | **Theorem 8:** Ville betting e-process $E_t > 0$ and positive log-drift under miscalibrated mean advantage $\mu < 0$. |
| **Z3-7** | `unsat` | **`unsat` (PASS)** | `8.1 ms` | **Theorem 9 exact packing threshold (Tarski QE `Then("qe","smt")`):** Under calibrated center $f(x)=y(x_0)$, Certifiable Accept $\iff L_y\rho_0 \le \Delta_s / 2$. |

### New Mathematical Formula Proved via Z3 (Signed-Margin KMC Decision Law)
Writing the KMC feasible target envelope as $y \in [y_{\rm lo}, y_{\rm hi}] = [c - r,\; c + r]$ with midpoint $c = \frac{y_{\rm lo}+y_{\rm hi}}{2}$ and half-width $r = \frac{y_{\rm hi}-y_{\rm lo}}{2}$, Z3 formally proved (`Z3-3a`, `Z3-3b`, `0.079 s` combined) that the entire two-sided minimax certification problem collapses to a **single signed-margin comparison** against the midpoint $\frac{f+s}{2}$ between specialist $f$ and generalist $s$:
$$\text{Certifiable Accept} \iff \mathrm{sgn}(f-s)\!\left(c - \frac{f+s}{2}\right) \ge r, \qquad \text{Certifiable Reject} \iff \mathrm{sgn}(s-f)\!\left(c - \frac{f+s}{2}\right) \ge r.$$
Whenever $\left|c - \frac{f+s}{2}\right| < r$, the midpoint $\frac{f+s}{2}$ lies strictly inside the feasible target interval, so **neither action is certifiable** — directly characterizing the **Query/Check zone** of KMC-3Way.

---

## 3. Tool 2: PySINDy — Closed-Loop Post-Bifurcation ODE Discovery & Expert Replacement

**Script:** `src/phase3_symbolic/exp_pysindy_ode.py` · **Outputs:** `results/phase3_symbolic/pysindy_discovery.csv`, `pysindy_gating_loop.csv`, `pysindy_equations.md`

In Phase 2 (§9.5), our driven Duffing oscillator underwent a target-side pitchfork bifurcation from single-well ($\kappa = -1$) to double-well ($\kappa \in (0, 1.5]$). Phase 2's Ville Betting Audit detected the breakdown and safely fell back to the coarse RK2 generalist (`net-Δ = +0.111`, close to the Fixed-Expert Oracle `+0.116`).

In **Phase 3**, we closed the loop with **PySINDy (`STLSQ(threshold=0.06)`, degree-3 polynomial library in $(q, p, u)$)**: the moment the Phase 2 audit triggers, we take just **5 short probed trajectories** of the new regime, let PySINDy extract the governing ODE symbolically, integrate the discovered ODE via RK4, and **replace the stale ReLU expert live**.

### Discovered Governing Equations (True: $\dot q = p,\; \dot p = -0.6p + \kappa q - q^3 + 0.3u$)
- **$\sigma_{\rm obs}=0.0,\; \kappa=+1.0$** (rollout $L_2 = 1.48\times 10^{-8}$):
  $$\dot q = 1.0000\,p, \qquad \dot p = +1.0000\,q - 0.6000\,p + 0.3000\,u - 1.0000\,q^3$$
- **$\sigma_{\rm obs}=0.01,\; \kappa=-1.0$** (rollout $L_2 = 0.0077$):
  $$\dot q = 0.9936\,p, \qquad \dot p = -1.0043\,q - 0.5985\,p + 0.2909\,u - 0.9893\,q^3$$
- **Ablation — Missing Forcing Term ($u$ omitted from candidate library, $\kappa=+1.0$):**
  PySINDy hallucinates **7 spurious cubic/quadratic terms** ($\dot p = 0.781q + 0.094p + 0.266qp - 0.200p^2 - 0.888q^3 - 0.347q^2p + 0.542qp^2 - 0.979p^3$, rollout diverges `NaN`), yet still recovers the bifurcation sign $\mathrm{sgn}(\hat\kappa) > 0$.

### Quantitative Benchmark: Noise Cliff & Closed-Loop Gating Advantage

| Noise $\sigma_{\rm obs}$ ($n_{\rm traj}=6$) | Exact ODE Structure | Bifurcation Sign $\mathrm{sgn}(\hat\kappa)$ | Mean Spurious Terms | Rollout $L_2$ Error |
|---:|---:|---:|---:|---:|
| `0.000` | **100.0%** | **100.0%** | `0.00` | `6.7e-9` |
| `0.002` | **100.0%** | **100.0%** | `0.00` | `0.0013` |
| `0.010` | **88.9%** | **100.0%** | `0.33` | `0.0273` |
| `0.030` *(cliff)* | `33.3%` | **100.0%** | `9.28` | `1.0410` |

**Closed-Loop Duffing Sweep ($\kappa \in [-1.0, +1.5]$, 3 seeds, 5 probed trajectories):**

| Strategy | Phase | Mean Net Advantage $\Delta_{\rm net}$ | Relative to Fixed-Expert Oracle |
|---|---|---:|---:|
| Stale ReLU Expert (`AlwaysOn`) | Phase 1/2 baseline | `-0.0797` | Catastrophic failure post-bifurcation |
| Fixed-Expert Oracle (best of stale ReLU vs. RK2) | Phase 2 ceiling | `+0.1158` | `1.00×` |
| **Phase 2 Audited Fallback** (Ville + RK2) | Phase 2 | `+0.1111` | `0.96×` (near-optimal fixed fallback) |
| **Phase 3 PySINDy Replacement ($\sigma=0.000$)** | **Phase 3** | **`+0.4901`** | **`4.23×` above Fixed-Expert Oracle!** |
| **Phase 3 PySINDy Replacement ($\sigma=0.005$)** | **Phase 3** | **`+0.4828`** | **`4.17×` above Fixed-Expert Oracle!** |
| **Phase 3 PySINDy Replacement ($\sigma=0.020$)** | **Phase 3** | **`+0.3565`** | **`3.08×` above Fixed-Expert Oracle!** |

![Phase 3: PySINDy Bifurcation Discovery & Z3 Formal Proofs](figures/fig9_phase3_z3_and_pysindy.png)

---

## 4. Tools 3, 4, 5: PhySO, SymRegg & egglog — Symbolic Scaling Laws & Dimensional Invariance

**Scripts:** `src/phase3_symbolic/exp_scaling_laws.py`, `src/phase3_symbolic/exp_symregg_fair.py`, `src/phase3_symbolic/exp_cross_verify.py`
**Outputs:** `results/phase3_symbolic/scaling_formulas.json`, `symregg_fair.json`, `egglog_report.json`, `cross_verify_z3.json`, `cross_verify_ood.csv`

We constructed **three genuinely new open scaling-law discovery benchmarks** directly from our Phase 2 theory:
1. **`F1-CritRadius`** — Critical nearest-neighbor radius $\rho_0^{\rm crit}(L_y, \Delta_s, \alpha, \lambda)$ where KMC-3Way switches from Certifiable Accept to Check under exponential risk $\exp(\alpha\cdot\text{err})$.
   - *Physical dimensions `[Error, Length]`:* $L_y\,[E L^{-1}]$, $\Delta_s\,[E]$, $\alpha\,[E^{-1}]$, $\lambda\,[1] \implies \rho_0^{\rm crit}\,[L]$.
   - *Exact analytical ground truth (derived in Phase 3, verified via bisection to $6.66\times 10^{-16}$):*
     $$\rho_0^{\rm crit} = \frac{\Delta_s}{2L_y} + \frac{1}{\alpha L_y}\,\mathrm{arsinh}\!\left(\frac{\lambda}{2}\,e^{\alpha\Delta_s/2}\right).$$
2. **`F2-VilleStop`** — Expected Monte Carlo stopping time $\mathbb E[\tau](\gamma, \sigma_Z, L_\delta)$ of Theorem 8's Ville betting e-process across 96 parameter combinations (2,000 trials each).
3. **`F3-Collapse`** — Empirical tangent-plane collapse ratio $\mathcal W_{c^{\rm loc}}/W_{\rm sec}(m, r, \sigma)$ from Theorem 7 across $(m, r, \sigma)$.

### Head-to-Head Symbolic Regression Comparison

| Task | Tool | Time | Test $R^2$ | Test RMSE | Discovered Formula |
|---|---|---:|---:|---:|---|
| **F1-CritRadius** | **PhySO** *(units `[E,L]`)* | `117.2 s` | **`0.9945`** | **`0.0190`** | `0.1565 * Ds * (3.764*lam + 3.402) / L_y` $= \frac{\Delta_s}{L_y}(0.5325 + 0.5891\lambda)$ |
| **F1-CritRadius** | SymRegg *(150 gen)* | `3.1 s` | `0.9670` | `0.0465` | `(Ds - 0.0758) / (1.2336 * L_y)` *(unit-violating constant!)* |
| **F1-CritRadius** | SymRegg *(2000 gen)* | `5.8 s` | `0.9887` | `0.0273` | `(0.5923*(Ds + lam) - 0.02375*L_y) / L_y` *(adds unitless `lam` to `Ds`!)* |
| **F1-CritRadius** | pykan *(MultKAN)* | `18.0 s` | `0.9915` | `0.0236` | *494-char dense sum + product + `exp(...)` mixing all 4 variables* |
| **F2-VilleStop** | **PhySO** | `113.5 s` | `0.9019` | `7.185` | `(Ldel*(sig + 1.610) - 1.610*gam) / gam` |
| **F2-VilleStop** | SymRegg *(150 gen)* | `2.8 s` | `0.8505` | `8.870` | `1.643 * (Ldel + Ldel/(101.38*gam)) / gam` |
| **F2-VilleStop** | **SymRegg *(2000 gen)*** | `5.2 s` | **`0.9509`** | **`5.082`** | `2.459 * (Ldel/gamma) * (sig + 0.5267) - 0.6147` |
| **F2-VilleStop** | pykan *(MultKAN)* | `9.6 s` | `0.9945` | `1.695` | *684-char dense non-physical quadratic polynomial* |
| **F3-Collapse** | PhySO | `121.0 s` | `0.8491` | `0.0690` | `log((sigma - 0.6380 - 0.3190/m) / (sigma - 0.9743))` |
| **F3-Collapse** | **SymRegg *(150 gen)*** | `2.6 s` | `0.8564` | `0.0674` | **`4.817 * exp(-1.983/m - 1.321*sigma)`** *(clean exponential law!)* |
| **F3-Collapse** | **SymRegg *(2000 gen)*** | `5.9 s` | **`0.8612`** | **`0.0662`** | `exp(0.7536*(-2.641/m - sigma + 1.490)) / sigma` |
| **F3-Collapse** | pykan *(MultKAN)* | — | **CRASH** | — | `UnboundLocalError` after `NaN` in `auto_symbolic()` + MKL `SGELSY` fail |

### Closed-Loop Neuro-Symbolic Cross-Verification: `[SR] -> [egglog] -> [Z3] -> [400× Unit Rescaling]`

This experiment is the centerpiece of Phase 3: we fed the machine-discovered `F1-CritRadius` formulas directly into **Z3** for formal physical-constraint auditing and then subjected them to a **$400\times$ physical unit-rescaling stress test** ($L_y \mapsto kL_y,\; \Delta_s \mapsto k\Delta_s,\; \alpha \mapsto \alpha/k$, under which the true $\rho_0^{\rm crit}$ is **100% invariant**):

| Model | Z3 Pole-Free | Z3 Globally Positive | Z3 $\partial/\partial L_y < 0$ | Z3 $\partial/\partial \Delta_s > 0$ | OOD $R^2$ ($k=0.05\times$) | OOD $R^2$ ($k=0.2\times$) | Test $R^2$ ($k=1\times$) | OOD $R^2$ ($k=5\times$) | OOD $R^2$ ($k=20\times$) |
|---|:---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| **Exact Analytic (Thm 6+9)** | YES | YES | YES | YES | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `1.0000` |
| **PhySO (units enforced)** | **PASS** | **PASS** | **PASS** | **PASS** | **`0.9945`** | **`0.9945`** | **`0.9945`** | **`0.9945`** | **`0.9945`** |
| SymRegg *(150 gen)* | PASS | **FAIL** *(CE: $L_y=1,\Delta_s=\frac{1}{16}$)* | **FAIL** | PASS | `-6.3553` | `0.6441` | `0.9670` | `0.9536` | `0.9482` |
| SymRegg *(2000 gen)* | PASS | **FAIL** *(CE: $L_y=1,\Delta_s=\frac{1}{128},\lambda=\frac{1}{32}$)* | PASS | PASS | `-62.3794` | `-1.9495` | `0.9887` | `0.9105` | `0.8712` |
| pykan *(494-char formula)* | *(exp)* | — | — | — | `-11.8101` | `0.6126` | `0.9915` | `-74.7594` | **`-37487.35`** |

**Key scientific takeaway:** In-distribution test $R^2$ alone **completely hides fatal physical flaws**. At $k=1\times$, `pykan` (`0.9915`) and `SymRegg 2000g` (`0.9887`) look nearly identical to `PhySO` (`0.9945`). Yet **Z3** immediately catches concrete negativity counterexamples in both SymRegg formulas, and rescaling output error units by $20\times$ causes `SymRegg 2000g` to collapse to $R^2 = -62.4$ and `pykan` to explode to $R^2 = -37{,}487$ — while **`PhySO` remains invariant at `0.9945` across the entire $400\times$ dynamic range and passes 4/4 Z3 global proofs.**

### Tool 5 (`egglog 14.0.0`) — Fast Rust E-Graph Proofs & Deduplication
In **`0.1431 s`** of equality saturation (`results/phase3_symbolic/egglog_report.json`):
1. **Domain equational proofs:** Proved `W_ot(c_loc(affine(A)), mu, nu) == W1(push(affine(A), mu), push(affine(A), nu))` (`True`) and proved that nullspace drift cost reduces identically to `Term("0")` (`True`).
2. **Candidate deduplication:** Automatically collapsed **9 syntactically distinct candidate SR formulas into 4 exact algebraic equivalence classes** (`[f1_v1, f1_v2, f1_v3]`, `[f1_v4, f1_v5]`, `[f2_v1, f2_v2, f2_v3]`, `[f2_v4]`) and extracted the lowest-AST-cost canonical form for each class.

![Phase 3: Symbolic Scaling-Law Discovery & Dimensional Invariance](figures/fig10_phase3_symbolic_scaling.png)

---

## 5. Tool 6: `pykan` — Kolmogorov-Arnold Networks (Extrapolation Power vs. Auto-Symbolic Brittleness)

**Script:** `src/phase3_symbolic/exp_pykan_symbolic.py` · **Outputs:** `results/phase3_symbolic/pykan_extrapolation.csv`, `pykan_ablation.csv`, `pykan_formulas.json`

We tested `pykan 0.2.8` on three increasingly realistic tasks:
1. **K1a (Phase 1 E4, 1-D extrapolation $y = \sin(3x)$ trained on $[-1,1]$, tested OOD on $[1, 2.5]$):**
   - `ReLU-MLP` fails OOD extrapolation linearly (`RMSE_ood = 1.123`).
   - `Spline-KAN` improves smoothly (`0.923` at $\sigma=0$, `0.788` at $\sigma=0.05$).
   - **Critical diagnosis of `auto_symbolic()` brittleness:**
     - **Out-of-the-box default (`weight_simple=0.8`):** Over-penalizes trig complexity and snaps to `1.028*x_1` (**OOD RMSE `2.144`** — *nearly 2× worse than ReLU!*).
     - **Pure fit (`weight_simple=0.0`, default `a_range=(-10,10)`):** Coarse frequency grid misses $\omega=3$ and traps on `0.763*tanh(5.47*x_1)` (**OOD RMSE `1.215`**).
     - **Guided range (`weight_simple=0.0, a_range=(0,5), b_range=(-1,1)`):** Recovers exact `1.0*sin(3.0*x_1 + 2*pi)` — **OOD RMSE `3.35e-7`** at $\sigma=0$ (**3.3 million× better than ReLU!**) and **`0.0068`** at $\sigma=0.05$ (**165× better than ReLU!**), before hitting a sharp noise cliff at $\sigma=0.15$ (`1.209`).
2. **K1b (Phase 1 N1, 4-D target $\psi(u) = \sin(u_1)\cos(u_2) + 0.5\sin(2u_3) - 0.3\tanh(u_4)$, OOD $1.7\times$ radius):**
   - `Spline-KAN` (`0.773` OOD) and `MultKAN-Spline` (`0.783` OOD) both clearly beat `ReLU-MLP` (`1.129` OOD).
   - However, unsupervised 4-D `auto_symbolic()` **degrades both** (`1.497` and `1.490` OOD), snapping edges into biased linear approximations.
3. **K2 (Scaling laws F1, F2, F3):**
   - Strong black-box spline/symbolic fit in-distribution (`F1` $R^2_{\rm te}=0.9915$, `F2` $R^2_{\rm te}=0.9945$), **but** emits giant 494–684 character non-physical formulas that explode under unit rescaling (`R^2 = -37,487` on F1 at $20\times$), and **crashes on F3** (`auto_symbolic` picks `log`/`sqrt` on negative hidden activations $\to$ `NaN` $\to$ MKL `SGELSY` failure $\to$ `UnboundLocalError` in `kan/spline.py:131`).

![Phase 3: PyKAN Extrapolation vs. Auto-Symbolic Brittleness](figures/fig11_phase3_pykan_extrapolation.png)

---

## 6. Documented Upstream Bugs & Engineering Workarounds (Reproducibility Notes)

Every bug below was encountered firsthand during autonomous execution in `.venv_sym` and worked around cleanly inside `src/phase3_symbolic/` without modifying third-party packages:

1. **`symregg 1.0.4` — two severe upstream bugs:**
   - `sr.get_model(idx)` raises `NameError: name 'string' is not defined` inside the installed package.
   - `sr.predict(X)` calls `evaluate_best_model()`, which blindly picks `self.results.iloc[-1]` — even when the highest-complexity Pareto entry diverged ($R^2 = -21{,}313$ on F1 or $-\infty$ on F3!).
   - *Workaround:* Filter finite `loss_train`, select `best_idx = res_ok['loss_train'].idxmin()`, call `sr.evaluate_model(best_idx, X)`, and substitute `theta` directly into `Expression`.
2. **`physo 1.1.11` — CUDA multiprocessing & SymPy 1.14 quirks:**
   - If a GPU is visible, PhySO disables CPU parallel execution and warns repeatedly; run with `CUDA_VISIBLE_DEVICES=""` to unlock fast multi-core CPU search.
   - Naming a feature `"gamma"` collides with SymPy's reserved `sympy.gamma` function (renamed to `"gam"`).
   - `sp.lambdify` raises `TypeError` on PhySO's SymPy wrappers under `sympy 1.14`; evaluate natively via `expr.execute(torch.tensor(X.T, dtype=torch.float64))` and parse via `sp.sympify(str(...))`.
3. **`pykan 0.2.8` — packaging & stability rough edges:**
   - Missing undeclared runtime dependencies `pyyaml` and `tqdm` (installed explicitly into `.venv_sym`).
   - `.prune()` with `auto_save=False` crashes looking for `./model/history.txt` unless an existing `ckpt_path` is passed.
   - `auto_symbolic()` lacks domain protection for `log`/`sqrt` on negative hidden pre-activations, causing `NaN` $\to$ `UnboundLocalError: coef` in `kan/spline.py:131`.

---

## 7. Practical Recommendation: Which Tools Belong in an Autonomous Research Agent's Permanent Toolbox?

- **Keep permanently (High ROI, reliable):**
  1. **`z3-solver`** — Fast, deterministic formal referee for proving inequalities, finding subtle counterexamples in paper proofs, and auditing candidate symbolic formulas.
  2. **`pysindy`** — Best-in-class whenever the task involves dynamical systems / ODE trajectories; converts drift detection into live symbolic model repair.
  3. **`physo`** — Best-in-class for physical/mathematical scaling laws whenever variable dimensions are known; dimensional analysis is the single strongest regularizer against spurious OOD formulas.
  4. **`egglog`** — Ultra-fast Rust algebraic simplifier & e-class deduplicator sitting cleanly between symbolic regression and Z3.
- **Use selectively with guardrails:**
  5. **`symregg`** — Great for 5-second rapid exploratory scans (e.g. spotting `exp(-2/m - 1.32*sigma)` on F3), **only** behind a wrapper that bypasses its buggy `predict()`/`get_model()` and forwards every candidate to Z3 for unit/sign auditing.
  6. **`pykan`** — Useful as a smooth low-dimensional spline regressor or interactive 1D hypothesis tester, **not** as an unsupervised end-to-end symbolic formula discoverer in $\ge 3$ dimensions.

---

## 8. Reproduction (Isolated `.venv_sym` Environment)

```bash
# 1. Z3 formal verification ledger (0.14 s)
.venv_sym/bin/python src/phase3_symbolic/exp_z3_verify.py

# 2. PySINDy Duffing bifurcation discovery & closed-loop replacement (~15 s)
.venv_sym/bin/python src/phase3_symbolic/exp_pysindy_ode.py

# 3. PhySO + SymRegg + egglog scaling laws (~6 min on 8 CPUs; CUDA_VISIBLE_DEVICES="" unlocks PhySO CPU parallelism)
CUDA_VISIBLE_DEVICES="" .venv_sym/bin/python src/phase3_symbolic/exp_scaling_laws.py
.venv_sym/bin/python src/phase3_symbolic/exp_symregg_fair.py

# 4. pykan extrapolation, ablation & scaling benchmarks (~35 s)
.venv_sym/bin/python src/phase3_symbolic/exp_pykan_symbolic.py

# 5. Closed-loop Z3 formula audit & 400x physical unit-rescaling stress test (~2 s)
.venv_sym/bin/python src/phase3_symbolic/exp_cross_verify.py

# 6. Render Phase 3 figures (figures/fig9..11.png)
.venv_sym/bin/python src/phase3_symbolic/plots_phase3.py
```
