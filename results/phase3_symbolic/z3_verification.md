# Z3 Formal Verification Ledger (Phase 3 — Tool 1)

| Check | Expected | Z3 Result | Status | Time (s) | Statement |
|---|---|---|---|---:|---|
| Z3-1 | `sat` | `sat` | **PASS** | 0.0021 | Automated counterexample refuting Phase 1 Theorem 3(iii) (LLC > 10*eps yet forall y': e' <= eps) |
| Z3-2 | `unsat` | `unsat` | **PASS** | 0.0410 | Machine-checked proof of Theorem 3' 5-link hierarchy: e <= KMC <= Sec_all <= Sec_1NN <= SecF_1NN <= LLC |
| Z3-3a | `unsat` | `unsat` | **PASS** | 0.0180 | Exact biconditional proof: Certifiable Accept <==> sgn(f-s)*(c - (f+s)/2) >= r |
| Z3-3b | `unsat` | `unsat` | **PASS** | 0.0585 | Exact biconditional proof: Certifiable Reject <==> sgn(s-f)*(c - (f+s)/2) >= r |
| Z3-4 | `unsat` | `unsat` | **PASS** | 0.0004 | Machine-checked proof of Theorem 6: 3-Way minimax regret <= 2-Way minimax regret universally |
| Z3-5 | `unsat` | `unsat` | **PASS** | 0.0016 | Machine-checked proof of Theorem 7: Smooth f(x)=||x||^2 has W_loc(fwd)=0, W_sec>0, W_loc(rev)>0 |
| Z3-6 | `unsat` | `unsat` | **PASS** | 0.0013 | Machine-checked proof of Theorem 8: Ville betting process positivity & supermartingale drift |
| Z3-7 | `unsat` | `unsat` | **PASS** | 0.0050 | Machine-checked proof (via Tarski QE) of Theorem 9 exact packing threshold: Certifiable Accept <==> L_y*rho_0 <= Delta_s / 2 |
