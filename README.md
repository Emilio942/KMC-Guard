# KMC-Guard: Geometry vs. Competence Threshold (`kr_gating_threshold`)

> *"We spent 10 theorems, 17 formal Z3 proofs, and 1,020,000 adversarial tests rigorously proving that unlabelled shift detectors are blind, gradients lie, local metrics collapse, high-dimensional geometry runs out of oxygen, and the mathematically optimal ML safety strategy is to wrap every prediction in paranoid Lipschitz spheres — while keeping a frozen pizza on standby and paying a martingale gambler to bet against your own model."*

**Formal Certification, 3-Way Minimax-Regret Gating, and Anytime-Valid Auditing Against Silent Model Failures**

This repository investigates a central question in ML reliability and selective deployment: **when can unsupervised distribution-shift geometry (such as Wasserstein-1 or sensitivity-weighted optimal transport) certify that a specialist model $f$ remains competent over a static fallback $s$, and when are labelled residual checks strictly unavoidable?**

Across four research phases — combining manual proofs, SMT verification (`Z3`), symbolic/ODE discovery (`PySINDy`, `PhySO`, `SymRegg`, `egglog`, `pykan`), 20-seed GPU experiments, and a full code/math hardening audit — we prove the exact separation line, build a tuning-free 3-way minimax gate (`KMC-3Way`), and ship a bounded-memory, zero-leakage streaming guard (`SilentErrorGuard`).

---

## Key Results at a Glance

| Pillar | Formal Result | Headline Takeaway |
|---|---|---|
| **KR Sharpness & Jumps** | Theorem 1, Props. 1.1–1.2, Prop. 7.1 | Under a global $K$-Lipschitz prior, $K\,W_1$ is the **pointwise tightest** valid unlabelled bound. Across a jump of height $J$, safe thresholds shrink quadratically ($\tau_W \propto \varepsilon^2$, jump modulus $\sqrt{2}\,J\sqrt{p_\Gamma r}$). |
| **Target-Switch Impossibility** | Theorem 2, Cor. 2.1 | Without a prior on the target $y$, **no unlabelled statistic** ($W_1$, pushforward OT, gradients, MMD, etc.) can detect target-side regime switches. |
| **Pushforward Dichotomy** | Theorems 4 & 5 | Secant OT $\mathcal W_{c^{\rm sec}_f}(\mu,\nu) = W_1(f_\#\mu, f_\#\nu)$ eliminates **100% of Euclidean false positives** on aligned nullspace drift, but creates **new false negatives** when $y$ varies along $\ker J_f$. |
| **Exact Minimax Certification** | Theorem 3' (Kirszbraun–McShane) | Refutes gradient-based LLC necessity (explicit counterexample: $\mathrm{LLC}=79.04 \gg \varepsilon=1$ while exact worst-case error $= 0.50$). $\mathrm{KMC}(x)$ is the **exact** minimax pointwise certificate with zero gradient calls. |
| **Tuning-Free 3-Way Gating** | Theorem 6 & Prop. 12.1 | Minimax-regret optimal rule $a^\star(x) = \arg\min\{(-M^-)^+, (M^+)^+, \lambda\}$ introduces **free certifiable rejection** (`Accept / Reject / Check`), closed-form 4-point $m=1$ formula, and certified $\delta_{\rm arc}$ outer bounds for $m \ge 2$. |
| **Tangent-Plane Collapse** | Theorem 7 | First-order local sensitivity OT $\mathcal W_{c^{\rm loc}}$ collapses identically to $0$ even on smooth $C^\infty$ experts ($f(x)=\|x\|_2^2$) whenever active codimension $r - m \ge 1$. Always use secant OT instead. |
| **Anytime Auditing & Split Safety** | Theorems 8 & 10 | Active Prior Falsification + sample-split **Ville Betting E-Process** breaks Theorem 2 with dimension-free stopping time $\mathbb E[\tau] = O(\gamma^{-2}\log(1/\delta))$, vanishing $O(1/n)$ regret, and exact post-selection Type-I control $\le \delta/2$. |
| **Intrinsic Packing Barrier** | Theorem 9 | Pointwise Lipschitz certificates require $n_{\rm ref} = \Omega((L_y/\Delta_s)^r)$ anchors in intrinsic dimension $r$ — self-diagnosed from $\mathcal D_{\rm ref}$ via LOO check rate, automatically routing between `KMC-3Way` and `Ville-SeqAudit` (`Auto-Audited-KMC v2`). |
| **6-Class Silent-Error Taxonomy** | `THEORY.md` §12, `AUDIT_AND_SILENT_ERRORS.md` | Classifies and stress-tests all 6 failure modes (**SE-1** through **SE-6**), including the fundamental $1-(1-w)^{m_0}$ detection limit on localized target islands. |

![Silent-Error Taxonomy & SE-5 Fundamental Detection Limit](figures/fig17_silent_error_taxonomy.png)

---

## Quickstart: `SilentErrorGuard`

[`SilentErrorGuard`](src/kmc.py) provides a drop-in, bounded-memory streaming wrapper with a strict **zero-leakage oracle interface** (`oracle_fn(idx)` is invoked exclusively on queried indices):

```python
import numpy as np
from src.kmc import SilentErrorGuard

# 1. Fit strictly on labelled in-distribution calibration data D_ref
guard = SilentErrorGuard(
    alpha=2.0,          # exponential utility decay u(e) = exp(-alpha * e)
    lam=0.05,           # per-sample oracle check cost
    delta_audit=0.02,   # Ville anytime-valid significance level
    m_probe=20,         # active prior-falsification & heterogeneity probe budget
    batch_size=1024,    # O(batch_size * n_ref) bounded memory
    seed=0,
)
guard.fit(X_ref, Y_ref, F_ref, S_ref, J_ref=J_ref)  # J_ref optional (extracts active subspace V_act)

# 2. Gate an unlabelled test stream X (oracle_fn only reveals labels for queried indices)
def oracle_fn(idx: np.ndarray) -> np.ndarray:
    return Y_stream[idx]

preds, use_expert, checked, info = guard.gate_stream(X_stream, F_stream, S_stream, oracle_fn)
print(f"Mode: {info['mode']} | Prior falsified: {info['falsified']} | Check rate: {checked.mean():.1%}")
```

---

## Documentation Map

| Document | Contents |
|---|---|
| [`THEORY.md`](THEORY.md) | Complete self-contained proofs: Theorems 1–10, Kirszbraun–McShane (Thm. 3'), Props. 1.1, 1.2, 4.1, 7.1, 12.1, and 6-class silent-error taxonomy. |
| [`REPORT.md`](REPORT.md) | Phase 1 & Phase 2 empirical results (E1–E8 synthetic, N1/N2a/N2b neural, Duffing ODE, UCI Digits, Clinical Diabetes). |
| [`PHASE3_SYMBOLIC_REPORT.md`](PHASE3_SYMBOLIC_REPORT.md) | Neuro-symbolic & formal toolbox evaluation: `Z3` proofs, `PySINDy` post-bifurcation ODE recovery, `PhySO` vs. `SymRegg` vs. `pykan` scaling laws, `egglog` e-graph simplification. |
| [`PHASE4_VERIFICATION_REPORT.md`](PHASE4_VERIFICATION_REPORT.md) | Publication-grade multi-seed verification: 9 extended Z3 proofs, 1M-point falsification, 10k-stream Ville audit, 128 SR trials, 15-seed `Safe-PySINDy`, 20-seed GPU CNN & California Housing (`Auto-Audited-KMC v2`). |
| [`AUDIT_AND_SILENT_ERRORS.md`](AUDIT_AND_SILENT_ERRORS.md) | Line-by-line core codebase & math audit (11 defects fixed), before-vs-after measurements, memory optimization (`145×–373×` RAM reduction), and SE-1..SE-6 stress tests. |

---

## Repository Structure

```text
kr_gating_threshold/
├── THEORY.md                       # Formal framework & complete proofs (Theorems 1–10)
├── REPORT.md                       # Phase 1 & Phase 2 research report
├── PHASE3_SYMBOLIC_REPORT.md       # Phase 3 neuro-symbolic & formal discovery report
├── PHASE4_VERIFICATION_REPORT.md   # Phase 4 multi-seed verification & stress-testing report
├── AUDIT_AND_SILENT_ERRORS.md      # Core code/math audit, bug fixes & silent-error taxonomy
├── src/
│   ├── kmc.py                      # Core library: KMC-3Way, Ville E-Process, Auto-v2, SilentErrorGuard
│   ├── gates.py                    # Wasserstein-1, Secant/Local OT, LLC & evaluation metrics
│   ├── benchmarks.py               # Synthetic benchmark suite E1–E8
│   ├── exp_*.py                    # Phase 1 & Phase 2 synthetic, neural, ODE & real-data scripts
│   ├── audit_silent_errors.py      # Deep audit, post-selection & 50k memory scaling harness
│   ├── phase3_symbolic/            # Z3, PySINDy, PhySO, SymRegg, egglog & pykan pipelines
│   └── phase4_verification/        # Suites V1–V5 (extended Z3, multi-seed SR, Safe-PySINDy, GPU real)
├── tests/
│   └── test_core_invariants.py     # Automated invariant, soundness, memory & zero-leakage test suite
├── figures/                        # All 17 figures (fig1..fig17.png)
└── results/                        # Summary CSVs, JSON verification ledgers & markdown tables
```

---

## Environment Setup

This project uses Python 3.12. Core experiments require only standard scientific Python + PyTorch + POT; Phase 3/4 symbolic/formal suites optionally add the symbolic toolbox:

```bash
# 1. Core environment (Phases 1, 2 & Audit)
python3.12 -m venv .venv12
source .venv12/bin/activate
pip install numpy scipy pandas scikit-learn matplotlib POT torch

# 2. Optional symbolic & formal verification environment (Phases 3 & 4)
python3.12 -m venv .venv_sym
source .venv_sym/bin/activate
pip install numpy scipy pandas scikit-learn matplotlib torch sympy pyyaml tqdm \
            z3-solver pysindy physo symregg egglog pykan
```

---

## Verification & Reproduction

### Fast Automated Regression Suite (~5 s)
Verifies all 11 audit fixes, Proposition 12.1 $m>1$ ball soundness, Theorem 10 sample-split martingale validity, bounded-memory chunking, and strict `SilentErrorGuard` zero-leakage invariants:

```bash
python tests/test_core_invariants.py
```

### Formal Proofs & Core Audits
```bash
# Phase 3 Z3 proofs (8/8 checks, < 0.2 s)
python src/phase3_symbolic/exp_z3_verify.py

# Phase 4 Suite V1: 9 extended Z3 proofs + 1,020,000-point falsification + 10,000-stream Ville audit (~2 s)
python src/phase4_verification/v1_formal_and_falsification.py

# Core silent-error taxonomy, post-selection bias & 50k x 10k memory scaling audit (~55 s)
python src/audit_silent_errors.py
```

### Full Phase Benchmarks
```bash
# Phase 1 & 2 synthetic + auto-regime routing
python src/exp_synthetic.py
python src/exp_synthetic_v2.py
python src/exp_auto_regime.py

# Phase 2 neural, Duffing ODE & real-world benchmarks
python src/exp_neural_v2.py
python src/exp_real_and_ode.py

# Phase 4 multi-seed GPU neural, 2D CNN & California Housing (Auto-Audited-KMC v2)
python src/phase4_verification/v4_neural_and_real_gpu.py
python src/phase4_verification/v4d_heterogeneity_fix_gpu.py
```
