# Phase 4 Suite V1 — Extended Formal SMT Verification & 1M-Point Falsification

## Extended Z3 Formal Checks

| Check | Expected | Result | Status | Time (ms) | Statement |
|---|---|---|---|---:|---|
| V1-1 | `unsat` | `unsat` | **PASS** | 5.12 | 4-anchor KMC hierarchy (exact QF_LRA via R_i=L_y*d_i): y in [y_lo,y_hi] & e <= KMC_4 <= Sec_all_4 <= Sec_1NN_4 |
| V1-2a | `unsat` | `unsat` | **PASS** | 0.87 | Noisy oracle check (|y_hat - y| <= eta): chosen error <= oracle_opt + 2*eta universally |
| V1-2b | `sat` | `sat` | **PASS** | 0.67 | Tightness witness for noisy oracle check: excess regret achieves exact 2*eta |
| V1-2c | `unsat` | `unsat` | **PASS** | 0.70 | NEW exact noisy-oracle 3-Way threshold: noisy check strictly beats 2-Way iff min(R_acc,R_rej) > lam + 2*eta |
| V1-3a | `unsat` | `unsat` | **PASS** | 13.15 | Lipschitz underestimation L_hat=(1-delta)L_y: excess error of certified Accept <= 2*delta*L_y*rho_0 |
| V1-3b | `sat` | `sat` | **PASS** | 1.91 | Exact tightness witness for Lipschitz misspecification excess error == 2*delta*L_y*rho_0 |
| V1-4a | `unsat` | `unsat` | **PASS** | 0.85 | Z3 audit PhySO F2-VilleStop: strictly positive tau > 0 over gamma in (0,1], sig>0, Ldel>=2 |
| V1-4b | `unsat` | `unsat` | **PASS** | 0.88 | Z3 audit SymRegg(2000g) F2-VilleStop: strictly positive tau > 0 over gamma in (0,1], sig>0, Ldel>=2 |
| V1-4c | `unsat` | `unsat` | **PASS** | 1.49 | Z3 audit F2-VilleStop monotonicity: both PhySO and SymRegg(2000g) strictly decrease in gamma |

## 1,000,000-Point Falsification (`src/kmc.py`): **PASS** (0 violations in 0.643s)

## 10,000-Stream Anytime Type-I Validity (Theorem 8 Ville E-Process, nominal $\delta=0.05$)

| Null Distribution | False-Reject Rate ($\le 0.025$) | Two-Sided Alarm ($\le 0.05$) | Streams | Horizon $T$ | Status |
|---|---:|---:|---:|---:|---|
| `rademacher_mean0` | `0.0120` | `0.0230` | 2000 | 250 | **PASS** |
| `uniform_mean0` | `0.0105` | `0.0215` | 2000 | 250 | **PASS** |
| `skewed_mean0` | `0.0075` | `0.0275` | 2000 | 250 | **PASS** |
| `positive_margin_0.05` | `0.0055` | `0.0440` | 2000 | 250 | **PASS** |
| `sparse_spikes_mean0` | `0.0070` | `0.0130` | 2000 | 250 | **PASS** |
