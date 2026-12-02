# Phase 4 Report: Publication-Grade Multi-Seed Verification, Hard Stress-Testing & Algorithmic Refinements

> **Strict Provenance Notice — Complete 4-Phase Map**
> This document covers **exclusively Phase 4**, executed under a strict scientific-accuracy mandate across **both CPU (16 threads) and GPU (RTX 3060 12 GB)** to harden every mathematical, algorithmic, and tool claim from Phases 1–3 with multi-seed 95% bootstrap confidence intervals, paired nonparametric significance tests, independent real-world & dynamical-system benchmarks, 1,000,000-point falsification, and clean end-to-end reproducibility audits.
>
> - **Phase 1** (`.venv12`): Base KR/LLC/Secant theory (Thms. 1–5), E1–E7, N1 $\to$ `REPORT.md` (§§1–8), `figures/fig1..4.png`.
> - **Phase 2** (`.venv12`): Erratum Thm. 3(iii), Thms. 3', 6–9, E8, N2a/b, Duffing, Digits, Diabetes $\to$ `REPORT.md` (§§9–11), `THEORY.md`, `figures/fig5..8.png`.
> - **Phase 3** (`.venv_sym`): First evaluation of the 6 `pip` symbolic/formal tools (`Z3`, `PySINDy`, `PhySO`, `SymRegg`, `egglog`, `pykan`) $\to$ `PHASE3_SYMBOLIC_REPORT.md`, `figures/fig9..11.png`.
> - **Phase 4** *(this report)*: `src/phase4_verification/*.py`, `results/phase4_verification/`, `figures/fig12..15.png` + additive upgrade `gate_auto_audited_kmc_v2` in `src/kmc.py`.

---

## 0. Master Scientific Verification Ledger (Suite V5)

Every major claim across Phases 1–4 was subjected to independent multi-seed, formal, or adversarial verification (`results/phase4_verification/verification_ledger.json`):

| ID | Verification Area | Verdict | Headline Quantitative Evidence |
|---|---|---|---|
| **C1** | Extended Formal SMT Proofs, Code Integrity & Ville Anytime Validity (**Suite V1**) | **CONFIRMED** | **9/9 extended Z3 proofs PASS** (incl. 4-anchor KMC in `5.1 ms`, new noisy-oracle threshold `lam + 2*eta`, exact Lipschitz misspecification tightness `2*delta*L_y*rho_0`); **0 / 1,020,000** code-vs-math violations in `src/kmc.py`; **10,000-stream Ville audit**: empirical false-reject `0.0055–0.0120 <= 0.025` across all 5 null distributions. |
| **C2** | Theorem 7 Fixed-Rank Tangent-Plane Collapse (**Suite V4a-1**, 20 seeds GPU) | **CONFIRMED** | At fixed active rank $r=8, d=32$: $m=1$ collapse $= \mathbf{0.0624}$ `[0.0449, 0.0846]`, reverse/forward asymmetry $\mathbf{10.10\times}$, paired Wilcoxon **$p = 9.54\times 10^{-7}$** across all $m\in\{1,2,4,8,16\}$. |
| **C3** | Real-World 2D CNN (`UCI Digits`) & 20,640-Sample `California Housing` (**Suites V4b, V4c, V4d**, 20 seeds GPU) | **REFINED & CONFIRMED** | Unsupervised $W_1$ is 100% blind on `Cal-BubbleCrash-Target` (`-0.3548` vs `-0.0007`, $p = 9.54\times 10^{-7}$). **Crucial finding:** Suite V4 exposed a heterogeneous-shift blind spot in Phase 2 `Auto-v1` (`+0.0285` vs `+0.0928` on `Cal-HighIncome`). Our zero-leakage **Phase 4 `Auto-Audited-KMC v2`** fixes it completely (`+0.1050` on `Cal-HighIncome`, $p=9.54\times 10^{-7}$), reaching **`+0.0692`** across all **260 real runs** (75% of Oracle `+0.0923`, beating both `Auto-v1` `+0.0490` and `Audited-KMC` `+0.0662`). |
| **C4** | `PySINDy` Multi-System Generalization + Holdout-Validated Safe-PySINDy (**Suite V3**, 15 seeds × 7 ODEs) | **CONFIRMED** | Beats Fixed-Expert Oracle unanimously across **all 6 well-specified ODE setups** (`Duffing`, `VanDerPol`, `Lorenz-Short`, `Lorenz-Medium`, `Pendulum-Fourier`, `Pendulum-LargeFourier`, **all $p = 3.05\times 10^{-5}$**) AND even on misspecified `Pendulum-PolyMisspec` ($p = 0.015$). **`Safe-PySINDy`** eliminates high-noise blowups (`+0.039` vs Raw `-0.083` at $\sigma=0.05, n_{\rm probe}=3$). |
| **C5** | Multi-Seed `PhySO` vs. `SymRegg` vs. `pykan` + Hard Nonlinear F1 (**Suite V2**, 128 SR runs) | **CONFIRMED** | `PhySO` (28/28 runs, **0% crash**) achieves **100% (16/16 seeds) 400× unit-rescaling survival** (`F1-Std` median `+0.9698`, `F1-HardNL` median `+0.9828`) vs. `SymRegg` (`26.7%`/`20.0%`, median `-21.6`/`-41.8`, **$p \le 9.2\times 10^{-5}$**) and `pykan` (`0%` survival, median **`-164,485` / `-61,629`**, **32.5% crash rate** across 40 seeds). |
| **C6** | Clean End-to-End Subprocess Reproducibility (**Suite V5**) | **CONFIRMED** | 4/4 clean subprocess re-runs (Phase 2 `exp_auto_regime`, Phase 3 `exp_z3_verify` & `exp_cross_verify`, Phase 4 `V1`) exit 0 with identical metrics. |

---

## 1. Suite V1: Extended Formal SMT Proofs (Z3), 1M-Point Code Falsification & 10k-Stream Ville Audit

**Script:** `src/phase4_verification/v1_formal_and_falsification.py` · **Outputs:** `results/phase4_verification/v1_formal_and_falsification.json` & `.md`

### 1.1 Nine New Machine-Checked Z3 Theorems & Audits (All 9/9 PASS in `26.8 ms` total)

| Check | Result | Time | Statement Formally Verified by Z3 |
|---|---|---:|---|
| **V1-1** | **`unsat` (PASS)** | `5.07 ms` | **4-Anchor KMC Hierarchy** (exact `QF_LRA` via $R_i = L_y d_i \ge 0$): $y \in [y_{\rm lo}, y_{\rm hi}]$ and $e \le \mathrm{KMC}_4 \le \mathrm{Sec}_{{\rm all},4} \le \mathrm{Sec}_{{\rm 1NN},4}$. |
| **V1-2a** | **`unsat` (PASS)** | `0.87 ms` | **NEW Noisy-Oracle Upper Bound:** If a check returns $\hat y$ with $|\hat y - y| \le \eta$, choosing $\arg\min(|\hat y-f|,|\hat y-s|)$ incurs true error $\le \min(|y-f|, |y-s|) + 2\eta$ universally. |
| **V1-2b** | **`sat` (PASS)** | `0.75 ms` | **Exact Tightness Witness:** Z3 synthesizes a concrete configuration achieving exact excess error $= 2\eta$. |
| **V1-2c** | **`unsat` (PASS)** | `0.74 ms` | **NEW Exact Noisy-Oracle 3-Way Threshold:** Noisy check (cost $\lambda$, noise $\eta$) strictly beats blind 2-Way minimax gating $\iff \min(R_{\rm acc}, R_{\rm rej}) > \lambda + 2\eta$. |
| **V1-3a** | **`unsat` (PASS)** | `13.79 ms` | **NEW Lipschitz Misspecification Upper Bound:** Under $\hat L_y = (1-\delta)L_y$, KMC-certified Accept incurs worst-case excess error $\le 2\delta L_y \rho_0$. |
| **V1-3b** | **`sat` (PASS)** | `2.04 ms` | **Exact Tightness Witness:** Z3 synthesizes a concrete configuration achieving exact excess error $= 2\delta L_y \rho_0$. |
| **V1-4a/b/c** | **`unsat` (PASS)** | `3.51 ms` | **Formal Audit of Phase 3 F2-VilleStop Formulas:** Both `PhySO` and `SymRegg(2000g)` stopping-time formulas are provably strictly positive ($\hat\tau > 0$) and strictly decreasing in $\gamma$ over $\gamma\in(0,1], \sigma_Z\in(0,2], L_\delta\in[2,10]$. |

### 1.2 1,020,000-Point Code-vs-Math Falsification & 10,000-Stream Ville Type-I Audit
- **V1-5 (`src/kmc.py` integrity):** Tested 1,000,000 randomized 4D multi-anchor configurations + 20,000 direct calls to production `kmc_interval_1d`, `advantage_extrema_1d` (checked against a 200-point brute-force grid), and `gate_kmc_3way`. **Violations: `0 / 1,020,000` (in `0.65 s`).**
- **V1-6 (Theorem 8 anytime Type-I validity, $T=250$, nominal $\delta=0.05$, 2,000 streams × 5 null distributions = 10,000 streams):**
  - `rademacher_mean0`: one-sided false-reject `1.20%` ($\le 2.5\%$), two-sided `2.30%` ($\le 5.0\%$) — **PASS**
  - `uniform_mean0`: `1.05%` / `2.15%` — **PASS**
  - `skewed_mean0`: `0.75%` / `2.75%` — **PASS**
  - `positive_margin_0.05`: `0.55%` / `4.40%` — **PASS**
  - `sparse_spikes_mean0`: `0.70%` / `1.30%` — **PASS**

---

## 2. Suite V2: 128-Run Multi-Seed Symbolic Regression Hardening & Strongly Nonlinear `F1-HardNonlinear`

**Scripts:** `src/phase4_verification/v2_sr_multiseed_and_hard_f1.py`, `v2b_symregg_merge.py` · **Outputs:** `results/phase4_verification/v2_sr_multiseed_summary.csv`, `v2_sr_multiseed_raw.json`, `v2_sr_multiseed_meta.json`

To eliminate any possibility of Phase 3 "seed luck" and to test a genuinely nonlinear scaling regime where $\alpha\Delta_s \in [1.5, 10.8]$, we ran **128 independent SR trials** across 4 tasks:
- **`PhySO` (`CUDA_VISIBLE_DEVICES=""`, 10 CPUs):** 8 seeds on `F1-Standard`, 8 seeds on `F1-HardNonlinear`, 6 seeds on `F2-VilleStop-HQ` (new 600,000-stream MC dataset, 5,000 trials/point), 6 seeds on `F3-Collapse` (**28 runs**).
- **`SymRegg` (bug-fixed selector, 15 distinct 90% training subsamples per task):** **60 runs** *(note: `SymRegg(alg="BestFirst")` has no RNG seed parameter and is deterministic on fixed data, so 90% subsampling provides fair independent variance)*.
- **`pykan` (`MultKAN`, `auto_symbolic`, 10 seeds per task):** **40 runs**.

### Complete Multi-Seed Comparison Table (95% Bootstrap CIs & Mann-Whitney U $p$-values)

| Task | Tool | Seeds | Crash Rate | Held-Out Test $R^2$ `[95% CI]` | 400× OOD Median $R^2$ | 400× Survival ($\ge 0.90$) | Z3 Physics Pass | $p$ (`PhySO` vs `SymRegg`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **F1-Standard** | **PhySO** | 8 | **0%** | **`0.9578`** `[0.934, 0.984]` | **`+0.9698`** | **100% (8/8)** | **100% (8/8)** | Test $R^2$: **`0.0105`** |
| **F1-Standard** | SymRegg | 15 | 0% | `0.8784` `[0.852, 0.907]` | `-21.61` | `26.7%` (4/15) | `60.0%` | 400× OOD: **`9.18e-5`** |
| **F1-Standard** | pykan | 10 | **30%** | `0.9769` `[0.966, 0.987]` | **`-164,485`** | **`0.0%`** | **`0.0%`** | — |
| **F1-HardNonlinear** | **PhySO** | 8 | **0%** | **`0.9808`** `[0.975, 0.986]` | **`+0.9828`** | **100% (8/8)** | `25.0%`* | Test $R^2$: **`0.0130`** |
| **F1-HardNonlinear** | SymRegg | 15 | 0% | `0.9409` `[0.899, 0.968]` | `-41.76` | `20.0%` (3/15) | `33.3%` | 400× OOD: **`2.45e-5`** |
| **F1-HardNonlinear** | pykan | 10 | **40%** | `0.9930` `[0.987, 0.997]` | **`-61,629`** | **`0.0%`** | **`0.0%`** | — |
| **F2-VilleStop-HQ** | **PhySO** | 6 | **0%** | **`0.9496`** `[0.936, 0.962]` | — | — | — | Test $R^2$: `0.0548` |
| **F2-VilleStop-HQ** | SymRegg | 15 | 0% | `0.9259` `[0.913, 0.939]` | — | — | — | — |
| **F2-VilleStop-HQ** | pykan | 10 | **40%** | `0.9295` `[0.861, 0.978]` | — | — | — | — |
| **F3-Collapse** | **PhySO** | 6 | **0%** | **`0.9655`** `[0.961, 0.970]` | — | — | — | Test $R^2$: **`0.0233`** |
| **F3-Collapse** | SymRegg | 15 | 0% | `0.9270` `[0.908, 0.946]` | — | — | — | — |
| **F3-Collapse** | pykan | 10 | **20%** | `0.9112` `[0.864, 0.952]` | — | — | — | — |

*\*Why `PhySO` Z3 pass dropped to 25% on `F1-HardNonlinear` (an insightful scientific finding!):* In the large-$\alpha\Delta_s$ regime, `PhySO` legitimately discovered asymptotic laws depending on the exact dimensionless invariant $\Pi = \alpha\Delta_s$, such as `0.135*Ds*(log(Ds*alpha*lam)+5.12)/L_y` (`400x_min = 0.991`) and `(0.740*lam + 0.688)*(Ds*alpha - 0.740)/(L_y*alpha)` (`R2 = 0.9965`, `400x_min = 0.9965`). Because those are large-$\Pi$ asymptotics, they go negative when $\Pi \to 0$ — and **Z3 automatically detected the exact asymptotic validity boundary ($\alpha\Delta_s > 0.74$)** while certifying seed 2 (`0.588*Ds*exp(0.938*lam)/L_y`, `R2 = 0.9835`) as **globally valid on all $\mathbb R_+^4$**!

### Highlight Newly Discovered Multi-Seed `PhySO` Formulas
- **F1-Standard** *(4 of 8 seeds independently converged to the same first-order asymptotic law!)*:
  $$\hat\rho_0^{\rm crit} = 0.549\,\frac{\Delta_s \alpha + \lambda}{L_y \alpha} = 0.549\!\left(\frac{\Delta_s}{L_y} + \frac{\lambda}{\alpha L_y}\right) \qquad (R^2_{\rm te} = \mathbf{0.9937},\; \text{400}\times\text{-invariant},\; \text{Z3 PASS}).$$
- **F2-VilleStop-HQ** *(clean theoretical empirical-Bernstein / Kelly stopping-time law!)*:
  $$\widehat{\mathbb E[\tau]} = 1.492\,L_\delta\left(1 + \frac{\sigma_Z}{\gamma}\right)^2 \quad (R^2_{\rm te} = 0.9492) \qquad \text{and best } R^2_{\rm te} = \mathbf{0.9711}.$$
- **F3-Collapse** *(ultra-compact Bose-Einstein-like scaling law in $\sigma(1 + 1/m)$!)*:
  $$\widehat{\frac{W_{\rm fwd}}{W_{\rm sec}}} = \frac{2.0}{\exp\!\big(\sigma(1 + 1/m)\big) - 1.621} \qquad (R^2_{\rm te} = \mathbf{0.9733},\; \text{vs. Phase 3 best } 0.861!).$$

![Phase 4 Suite V2: Multi-Seed Symbolic Regression & Hard Nonlinear F1](figures/fig12_phase4_sr_multiseed_and_hard_f1.png)

---

## 3. Suite V3: 15-Seed `PySINDy` Generalization Across 4 Nonlinear ODE Families & Holdout-Validated `Safe-PySINDy`

**Script:** `src/phase4_verification/v3_pysindy_generalization.py` · **Outputs:** `results/phase4_verification/v3_pysindy_4systems_15seed.csv`, `v3_pysindy_phase_diagram.csv`, `v3_pysindy_summary.json`

To verify that Phase 3's Duffing result wasn't a one-system artifact, we tested **7 dynamical-system configurations across 4 structurally distinct ODE families × 15 seeds each** ($\sigma_{\rm obs}=0.005, n_{\rm probe}=5$), and introduced **Holdout-Validated `Safe-PySINDy`** (fits PySINDy on $n_{\rm probe}-1$ probed trajectories, vets RK4 rollout on the 1 held-out noisy probe trajectory, and falls back to Phase-2 Audited RK2 if it diverges or loses to the generalist):

| Dynamical System (15 seeds, shifted regimes) | `AlwaysOn` (stale MLP) | Fixed-Expert Oracle | Phase 2 Audited | Raw PySINDy | **Safe-PySINDy `[95% CI]`** | Accept Rate | $p$ (`Safe > Oracle`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Duffing** *(2D Pitchfork)* | `-0.1552` | `+0.0281` | `+0.0078` | `+0.3049` | **`+0.3000`** `[0.290, 0.307]` | `99%` | **`3.05e-5`** |
| **Van der Pol** *(2D Hopf Limit Cycle)* | `-0.0887` | `+0.0041` | `-0.0040` | `+0.3294` | **`+0.3294`** `[0.325, 0.334]` | `100%` | **`3.05e-5`** |
| **Lorenz-Short** *(3D Chaos, $T=0.45$)* | `+0.1842` | `+0.1852` | `+0.1801` | `+0.9852` | **`+0.9852`** `[0.984, 0.987]` | `100%` | **`3.05e-5`** |
| **Lorenz-Medium** *(3D Chaos, $\sim 1$ Lyap.)* | `+0.0841` | `+0.1341` | `+0.0876` | `+0.8113` | **`+0.8113`** `[0.805, 0.817]` | `100%` | **`3.05e-5`** |
| **Pendulum-Fourier** *(Transcendental `sin`)* | `-0.2489` | `+0.0021` | `-0.0036` | `+0.3591` | **`+0.3591`** `[0.356, 0.362]` | `100%` | **`3.05e-5`** |
| **Pendulum-LargeFourier** *($|\theta_0|\le 3$)* | `-0.1630` | `+0.0617` | `+0.0074` | `+0.5008` | **`+0.5008`** `[0.493, 0.508]` | `100%` | **`3.05e-5`** |
| **Pendulum-PolyMisspec** *(No `sin`, $|\theta_0|\le 3$)* | `-0.1630` | `+0.0617` | `+0.0074` | `+0.0756` | **`+0.1043`** `[0.069, 0.139]` | `56%` | **`0.0151`** *(Safe > Raw: `0.047`)* |

**Key operational discovery from the `(noise × n_probe)` phase diagram (10 seeds):**
- At high noise (`sigma = 0.05, n_probe = 3`), **Raw PySINDy turns negative (`-0.083`)**, whereas **`Safe-PySINDy` stays positive (`+0.039`)** by rejecting 80% of corrupted fits.
- At `n_probe >= 5`, holding out 1 trajectory costs virtually zero accuracy (`+0.375` vs `+0.375` at $\sigma=0.005$; `+0.202` to `+0.294` even at $\sigma=0.05$) while providing a hard zero-cost safety guard.
- **Additional upstream quirk found in `pysindy 2.1.0`:** `multiple_trajectories=True` was removed from `SINDy.fit()`, and `model.predict(...).ravel()` returns a `pysindy.utils._axes.AxesArray` whose `.ravel()` strips `.axes`, raising `AttributeError` on scalar multiplication unless wrapped with `np.asarray(..., dtype=np.float64)`.

![Phase 4 Suite V3: 15-Seed PySINDy Generalization & Safe-PySINDy Guard](figures/fig13_phase4_pysindy_4systems.png)

---

## 4. Suites V4 & V4d: 20-Seed RTX 3060 GPU Verification & Heterogeneity-Aware `Auto-Audited-KMC v2`

**Scripts:** `src/phase4_verification/v4_neural_and_real_gpu.py`, `v4d_heterogeneity_fix_gpu.py` · **Outputs:** `results/phase4_verification/v4*_20seed.csv`, `v4_summary_and_stats.json`, `v4d_heterogeneity_v2_summary.json`

### 4.1 Theorem 7 Collapse & Theorem 9 Ambient Scaling (20 Seeds, GPU)
- **Fixed-rank collapse (`r=8, d=32`, 20 seeds):** $W_{\rm fwd}/W_{\rm sec}$ climbs monotonically from **`0.0624 [0.0449, 0.0846]`** at $m=1$ ($10.10\times$ asymmetry) to `0.2809` ($m=2$), `0.6105` ($m=4$), `0.7802` ($m=8$), `0.8250` ($m=16$) — **$p = 9.54\times 10^{-7}$** at every $m$.
- **Ambient dimension scaling (`d=4..128, r=4`, 20 seeds):** Under `TargetSwitch-Flip`, `Unsupervised-W1` is completely blind at every dimension (`-0.188` at $d=4$ to `-0.130` at $d=128$), while `Auto-Audited-KMC` holds **`-0.0046` to `-0.0034`** across the entire $32\times$ dimension range.

### 4.2 Real 2D CNN (`UCI Digits`) & Large-Scale `California Housing` (20,640 Samples, 20 Seeds) — Discovery & Fix of the Heterogeneous-Shift Blind Spot!

Running 20 seeds on **real high-dimensional benchmarks** (a real 2D CNN on `UCI Digits` + a Deep Residual MLP on 20,640-sample `California Housing`) uncovered a genuine limitation of Phase 2's `Auto-Audited-KMC (v1)`: because `p_loo > 0.35` in $d \ge 8$, `Auto-v1` routed unconditionally to stream-level `Ville-SeqAudit`, which protected homogeneous shifts (`Cal-FarNorth: -0.0004`) but threw away ~70% of per-sample Oracle capture on **heterogeneous** real shifts (`Cal-HighIncome: +0.0285` vs `Audited-KMC +0.0928`; `Digits-Rot30: +0.0407` vs `+0.1267`).

We therefore designed and verified **Phase 4 `Auto-Audited-KMC v2`** (`gate_auto_audited_kmc_v2`, added cleanly to `src/kmc.py`): using **only the same $m_{\rm probe}=20$ active-falsification labels**, it computes the empirical heterogeneity value $\hat H = \frac{1}{m_0}\sum \max(Z_t,0) - \max(\bar Z, 0)$ and routes to re-anchored per-sample `KMC-3Way` iff the prior is not falsified AND $\hat H > 1.25\lambda$ (else `Ville-SeqAudit`):

| Real Benchmark Shift (20 seeds, GPU) | `AlwaysOn` | `Unsup-W1` | `Audited-KMC` (Ph.2) | `Auto-v1` (Ph.2) | **`Auto-v2` (Ph.4 NEW)** | Oracle | $p$ (`v2 > v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`Cal-SoCal-InDist`** | `+0.0834` | `+0.0849` | `+0.0866` | `+0.0858` | **`+0.0922`** | `+0.1359` | **`9.93e-4`** |
| **`Cal-HighIncome`** *(heterogeneous!)* | `-0.0444` | `0.0000` | `+0.0928` | `+0.0285` | **`+0.1050`** | `+0.1378` | **`9.54e-7`** |
| **`Cal-CentralCoast`** *(geographic)* | `-0.3161` | `-0.0886` | `-0.0058` | `+0.0004` | **`+0.0025`** | `+0.0220` | `0.364` |
| **`Cal-BayArea`** *(geographic)* | `-0.4561` | `0.0000` | `+0.0026` | `+0.0003` | **`+0.0034`** | `+0.0277` | `0.904` |
| **`Cal-FarNorth`** *(homogeneous)* | `-0.6045` | `0.0000` | `-0.0187` | `-0.0004` | **`-0.0007`** | `+0.0047` | *(matches safe v1)* |
| **`Cal-BubbleCrash-Target`** *(target shock)* | `-0.3548` | **`-0.3548`** | `-0.0007` | `-0.0007` | **`-0.0007`** | `+0.0053` | *(500× safer than W1!)* |
| **`Digits-CNN Clean`** | `+0.3274` | `+0.3275` | `+0.3221` | `+0.3262` | **`+0.3261`** | `+0.3281` | — |
| **`Digits-CNN Rot-30`** *(heterogeneous!)* | `-0.0156` | `-0.0011` | `+0.1267` | `+0.0407` | **`+0.1267`** | `+0.1588` | **`9.54e-7`** |
| **`Digits-CNN Noise-0.4`** *(heterogeneous!)* | `+0.1217` | `+0.0754` | `+0.1858` | `+0.1347` | **`+0.1829`** | `+0.2173` | **`4.77e-6`** |
| **`Digits-CNN Noise-0.8`** *(heterogeneous!)* | `+0.0158` | `+0.0076` | `+0.0794` | `+0.0300` | **`+0.0689`** | `+0.1097` | **`6.68e-6`** |
| **`Digits-CNN Rot-60`** | `-0.2424` | `0.0000` | `+0.0041` | `+0.0003` | **`+0.0018`** | `+0.0333` | `0.337` |
| **`Digits-CNN Rot-90`** | `-0.2664` | `0.0000` | `-0.0054` | `-0.0002` | **`-0.0018`** | `+0.0242` | — |
| **`Digits-CNN LabelSwap-100%`** | `-0.0088` | `-0.0088` | `-0.0088` | `-0.0087` | **`-0.0065`** | `+0.0002` | **`4.42e-5`** |
| **OVERALL MEAN (13 shifts × 20 seeds = 260 runs)** | **`-0.1355`** | — | `+0.0662` | `+0.0490` | **`+0.0692`** *(75.0% of Oracle)* | `+0.0923` | **Best overall!** |

- Additional 20-seed tabular checks (`Breast Cancer` large-tumor & label-flip, `Diabetes` high-BMI & target-flip): `Auto-Audited-KMC` significantly beats `Unsupervised-W1` ($p = 9.54\times 10^{-7}$ on `Cancer-LargeTumor` and `Diab-HighBMI`, $p = 0.032$ on `Cancer-LabelFlip`, $p = 0.045$ on `Diab-TargetFlip`) and `AlwaysOn` ($p \le 0.0016$ on all 4).
- **$\hat L_y$ Misspecification Stress Sweep (`0.5×..2.0×`):** On `Cal-BubbleCrash-Target`, unaudited `KMC-3Way` drops to `-0.1162` at $0.5\times$, whereas `Auto-Audited-KMC` stays flat at **`-0.0007`** across the entire $4\times$ misspecification span.

![Phase 4 Suites V4 & V4d: 20-Seed RTX 3060 GPU Verification & Auto-v2](figures/fig14_phase4_real_20seed_and_v2.png)

![Phase 4 Suites V1 & V4a-2: 10,000-Stream Ville Anytime Validity & Dim Scaling](figures/fig15_phase4_formal_and_ville_audit.png)

---

## 5. Honest Limitations Confirmed by Phase 4

1. **Asymptotic vs. global validity in `PhySO`:** Dimensional analysis guarantees **unit invariance** (`100%` across 16/16 F1 seeds), **not** automatic global positivity outside the training box — in `F1-HardNonlinear`, 6 of 8 `PhySO` seeds discovered high-accuracy large-$\alpha\Delta_s$ asymptotics that go negative as $\alpha\Delta_s \to 0$. Pairing `PhySO` with **Z3 formal auditing** is therefore essential, not redundant.
2. **Unsupervised `pykan` is too unstable for autonomous pipelines:** Across 40 multi-seed runs, `pykan 0.2.8` crashed **32.5% of the time** (`NaN` $\to$ MKL `SGELSY` $\to$ `UnboundLocalError`), passed **0%** of Z3 physical checks, and exploded to median $R^2 = -164{,}485$ under unit rescaling.
3. **`Safe-PySINDy` requires $n_{\rm probe} \ge 5$ and sufficient trajectory excitation ($T_{\rm probe}$):** With $n_{\rm probe}=3$ (only 2 training trajectories after holdout) at moderate noise, holdout rejection can be over-conservative; and trajectories shorter than one oscillation period cause ill-conditioned derivative regression.
4. **High-dimensional homogeneous vs. heterogeneous tradeoff:** Solved cleanly in practice by `Auto-Audited-KMC v2` via empirical probe heterogeneity $\hat H$, provided the stream's heterogeneous subpopulation has mass $\gtrsim 1/m_{\rm probe}$ (tiny shifted islands of mass $\ll 5\%$ still require larger probe budgets).

---

## 6. Reproduction (Phase 4)

```bash
# Suite V1: Extended Z3 formal proofs + 1M falsification + 10k Ville audit (~2 s)
.venv_sym/bin/python src/phase4_verification/v1_formal_and_falsification.py

# Suite V2: 128-run multi-seed PhySO + SymRegg + pykan (~50 min CPU)
CUDA_VISIBLE_DEVICES="" .venv_sym/bin/python src/phase4_verification/v2_sr_multiseed_and_hard_f1.py
.venv_sym/bin/python src/phase4_verification/v2b_symregg_merge.py

# Suite V3: 15-seed PySINDy across 7 ODE configs + noise x probe phase diagram (~10.5 min CPU)
.venv_sym/bin/python src/phase4_verification/v3_pysindy_generalization.py

# Suites V4 & V4d: 20-seed GPU Neural, 2D CNN, California Housing (20,640) & Auto-v2 (~5 min RTX 3060)
.venv12/bin/python src/phase4_verification/v4_neural_and_real_gpu.py
.venv12/bin/python src/phase4_verification/v4d_heterogeneity_fix_gpu.py

# Suite V5: Clean repro audit + verification ledger + figures/fig12..15.png (~10 s)
.venv_sym/bin/python src/phase4_verification/v5_repro_audit.py
.venv_sym/bin/python src/phase4_verification/plots_phase4.py
```
