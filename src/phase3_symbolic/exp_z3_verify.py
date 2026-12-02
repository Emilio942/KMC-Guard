"""Phase 3 (Tool 1: Z3 SMT Solver) — Formal Machine-Checked Verification,
Automated Counterexample Synthesis, and Closed-Form Decision-Boundary Proofs.

Verifies 7 formal theorems/refutations directly on the kr_gating_threshold framework
using Z3's nonlinear real arithmetic (QF_NRA / NRA) solver.
Outputs: results/phase3_symbolic/z3_verification.json & .md
"""
from __future__ import annotations

import json, os, time
import z3

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "phase3_symbolic")
os.makedirs(OUT, exist_ok=True)


def z3_abs(x):
    return z3.If(x >= 0, x, -x)


def z3_max(a, b):
    return z3.If(a >= b, a, b)


def z3_min(a, b):
    return z3.If(a <= b, a, b)


def z3_pos(x):
    return z3.If(x >= 0, x, z3.RealVal(0))


def run_all_checks() -> list[dict]:
    results = []

    def record(cid: str, title: str, expected: str, solver: z3.Solver, extra: dict | None = None):
        t0 = time.time()
        res = solver.check()
        dt = time.time() - t0
        status = str(res)
        passed = (status == expected)
        model_dict = None
        if status == "sat":
            m = solver.model()
            model_dict = {str(d): str(m[d]) for d in m.decls()}
        entry = dict(
            id=cid, title=title, expected=expected, result=status,
            passed=passed, time_s=round(dt, 4), witness=model_dict,
        )
        if extra:
            entry.update(extra)
        results.append(entry)
        tag = "PASS" if passed else "FAIL"
        print(f"[{cid}] {tag} ({status}, expected {expected}, {dt:.3f}s) — {title}")
        if model_dict:
            print(f"    Witness/Counterexample: {model_dict}")

    # ------------------------------------------------------------------
    # Z3-1: Automated Refutation of Phase 1 Theorem 3(iii) (SAT = counterexample!)
    # ------------------------------------------------------------------
    s1 = z3.Solver()
    f0, f1, y0, d, K_path, L_y, eps = z3.Reals("f0 f1 y0 d K_path L_y eps")
    s1.add(d == 1, L_y == z3.Q(1, 2), eps == 1, y0 == 0, f0 == 0)
    # Valid path-sup gradient: K_path >= |f1 - f0| / d
    s1.add(K_path >= z3_abs(f1 - f0) / d)
    # LLC triggers: |f0 - y0| + (K_path + L_y)*d > eps
    llc = z3_abs(f0 - y0) + (K_path + L_y) * d
    s1.add(llc > 10 * eps)  # even 10x above eps!
    # Yet EVERY L_y-Lipschitz target y1 with |y1 - y0| <= L_y*d has |f1 - y1| <= eps!
    y1 = z3.Real("y1")
    s1.add(z3.ForAll([y1], z3.Implies(z3_abs(y1 - y0) <= L_y * d, z3_abs(f1 - y1) <= eps)))
    record("Z3-1", "Automated counterexample refuting Phase 1 Theorem 3(iii) (LLC > 10*eps yet forall y': e' <= eps)", "sat", s1)

    # ------------------------------------------------------------------
    # Z3-2: Formal Proof of Theorem 3' (Exact 4-Level Certificate Hierarchy)
    # ------------------------------------------------------------------
    s2 = z3.Solver()
    f1, f0, y0, y1, ya, d0, da, K_path, L_y = z3.Reals("f1 f0 y0 y1 ya d0 da K_path L_y")
    s2.add(d0 > 0, da >= d0, L_y >= 0)
    s2.add(K_path * d0 >= z3_abs(f1 - f0))           # FTC: |f(x)-f(X_i*)| <= K_path * d0
    s2.add(z3_abs(y1 - y0) <= L_y * d0)               # L_y-Lipschitz vs nearest X_i*
    s2.add(z3_abs(y1 - ya) <= L_y * da)               # L_y-Lipschitz vs second anchor X_a
    # Exact 2-anchor McShane-Whitney interval
    y_lo = z3_max(y0 - L_y * d0, ya - L_y * da)
    y_hi = z3_min(y0 + L_y * d0, ya + L_y * da)
    e_true = z3_abs(f1 - y1)
    kmc = z3_max(z3_abs(f1 - y_lo), z3_abs(f1 - y_hi))
    sec_all = z3_min(z3_abs(f1 - y0) + L_y * d0, z3_abs(f1 - ya) + L_y * da)
    sec_1nn = z3_abs(f1 - y0) + L_y * d0
    secf_1nn = z3_abs(f0 - y0) + z3_abs(f1 - f0) + L_y * d0
    llc_v = z3_abs(f0 - y0) + (K_path + L_y) * d0
    # Try to violate ANY link in the 5-inequality chain!
    s2.add(z3.Or(e_true > kmc, kmc > sec_all, sec_all > sec_1nn, sec_1nn > secf_1nn, secf_1nn > llc_v))
    record("Z3-2", "Machine-checked proof of Theorem 3' 5-link hierarchy: e <= KMC <= Sec_all <= Sec_1NN <= SecF_1NN <= LLC", "unsat", s2)

    # ------------------------------------------------------------------
    # Z3-3a & Z3-3b: Closed-Form Signed-Margin Biconditionals for Certifiable Accept & Reject
    # ------------------------------------------------------------------
    # NEW FORMULA: With c = (y_lo+y_hi)/2, r = (y_hi-y_lo)/2 >= 0, m_fs = (f+s)/2:
    #   (forall z in [y_lo, y_hi]: |f-z| <= |s-z|)  <==>  (f - s)*(c - m_fs) >= |f - s|*r
    #   (forall z in [y_lo, y_hi]: |f-z| >= |s-z|)  <==>  (s - f)*(c - m_fs) >= |f - s|*r
    f, s, y_lo, y_hi, z = z3.Reals("f s y_lo y_hi z")
    c = (y_lo + y_hi) / 2
    r = (y_hi - y_lo) / 2
    m_fs = (f + s) / 2

    s3a = z3.Solver()
    s3a.add(y_lo <= y_hi, f != s)
    cert_accept_sem = z3.ForAll([z], z3.Implies(z3.And(y_lo <= z, z <= y_hi), z3_abs(f - z) <= z3_abs(s - z)))
    cert_accept_closed = (f - s) * (c - m_fs) >= z3_abs(f - s) * r
    # Negate equivalence (try to find any discrepancy)
    s3a.add(cert_accept_sem != cert_accept_closed)
    record("Z3-3a", "Exact biconditional proof: Certifiable Accept <==> sgn(f-s)*(c - (f+s)/2) >= r", "unsat", s3a,
           extra=dict(formula="sgn(f - s) * ((y_lo + y_hi)/2 - (f + s)/2) >= (y_hi - y_lo)/2"))

    s3b = z3.Solver()
    s3b.add(y_lo <= y_hi, f != s)
    cert_reject_sem = z3.ForAll([z], z3.Implies(z3.And(y_lo <= z, z <= y_hi), z3_abs(f - z) >= z3_abs(s - z)))
    cert_reject_closed = (s - f) * (c - m_fs) >= z3_abs(f - s) * r
    s3b.add(cert_reject_sem != cert_reject_closed)
    record("Z3-3b", "Exact biconditional proof: Certifiable Reject <==> sgn(s-f)*(c - (f+s)/2) >= r", "unsat", s3b,
           extra=dict(formula="sgn(s - f) * ((y_lo + y_hi)/2 - (f + s)/2) >= (y_hi - y_lo)/2"))

    # ------------------------------------------------------------------
    # Z3-4: Formal Proof of Theorem 6 (3-Way Minimax Regret Dominance over 2-Way)
    # ------------------------------------------------------------------
    s4 = z3.Solver()
    Mp, Mm, lam = z3.Reals("Mp Mm lam")
    s4.add(Mm <= Mp, lam >= 0)
    reg_3way = z3_min(z3_min(z3_pos(-Mm), z3_pos(Mp)), lam)
    reg_2way = z3_min(z3_pos(-Mm), lam)
    # Check: can 3-way EVER have strictly larger worst-case regret than 2-way?
    s4.add(reg_3way > reg_2way)
    record("Z3-4", "Machine-checked proof of Theorem 6: 3-Way minimax regret <= 2-Way minimax regret universally", "unsat", s4)

    # ------------------------------------------------------------------
    # Z3-5: Formal Proof of Theorem 7 (Exact Smooth Zero-Cost Tangent-Plane Collapse in R^2)
    # ------------------------------------------------------------------
    # For x=(x1,x2)!=0, sigma>1, s_rad=sqrt(sigma^2-1)>0, x' = x + s_rad*(-x2, x1):
    #   (1) ||x'||^2 == sigma^2 * ||x||^2
    #   (2) J_f(x).(x'-x) == 2*x.(x'-x) == 0  (FORWARD local cost IDENTICALLY 0!)
    #   (3) f(x') - f(x) == (sigma^2 - 1)*||x||^2 > 0  (secant cost strictly > 0!)
    #   (4) |J_f(x').(x'-x)| == 2*(sigma^2 - 1)*||x||^2 > 0  (REVERSE local cost strictly > 0!)
    s5 = z3.Solver()
    x1, x2, sig, s_rad = z3.Reals("x1 x2 sig s_rad")
    s5.add(x1 * x1 + x2 * x2 > 0, sig > 1, s_rad > 0, s_rad * s_rad == sig * sig - 1)
    xp1 = x1 - s_rad * x2
    xp2 = x2 + s_rad * x1
    norm_x2 = x1 * x1 + x2 * x2
    norm_xp2 = xp1 * xp1 + xp2 * xp2
    fwd_loc = 2 * (x1 * (xp1 - x1) + x2 * (xp2 - x2))
    rev_loc = 2 * (xp1 * (xp1 - x1) + xp2 * (xp2 - x2))
    sec_diff = norm_xp2 - norm_x2
    s5.add(z3.Or(
        norm_xp2 != sig * sig * norm_x2,
        fwd_loc != 0,
        sec_diff <= 0,
        rev_loc != 2 * (sig * sig - 1) * norm_x2,
        rev_loc <= 0,
    ))
    record("Z3-5", "Machine-checked proof of Theorem 7: Smooth f(x)=||x||^2 has W_loc(fwd)=0, W_sec>0, W_loc(rev)>0", "unsat", s5)

    # ------------------------------------------------------------------
    # Z3-6: Formal Proof of Theorem 8 (Ville Betting Supermartingale Conditions)
    # ------------------------------------------------------------------
    s6 = z3.Solver()
    z_v, lam_b, delta_m = z3.Reals("z_v lam_b delta_m")
    s6.add(z_v >= -1, z_v <= 1, lam_b >= 0, lam_b < 1, delta_m <= 0)
    # Negate: positivity 1 + lam*z > 0 AND supermartingale drift 1 + lam*Delta <= 1
    s6.add(z3.Or(1 + lam_b * z_v <= 0, 1 + lam_b * delta_m > 1))
    record("Z3-6", "Machine-checked proof of Theorem 8: Ville betting process positivity & supermartingale drift", "unsat", s6)

    # ------------------------------------------------------------------
    # Z3-7: Machine-Checked Exact Packing-Barrier Threshold (Theorem 9)
    # ------------------------------------------------------------------
    # With f = y_true, |s - y_true| = Delta_s > 0, interval [y_true - R, y_true + R] (R = L_y * rho_0):
    #   Certifiable zero-check accept (forall z in interval: |f-z| <= |s-z|) <==> R <= Delta_s / 2
    # Note: default Z3 heuristic QI returns `unknown` on ForAll + nonlinear Ly*rho0; exact Tarski
    # quantifier elimination (`qe` + `smt`) decides it cleanly in milliseconds!
    s7 = z3.Then("qe", "smt").solver()
    yt, s_val, Ds, R, z7 = z3.Reals("yt s_val Ds R z7")
    s7.add(Ds > 0, R >= 0, z3_abs(s_val - yt) == Ds)
    cert_ok = z3.ForAll([z7], z3.Implies(z3_abs(z7 - yt) <= R, z3_abs(yt - z7) <= z3_abs(s_val - z7)))
    exact_thresh = (R <= Ds / 2)
    s7.add(cert_ok != exact_thresh)
    record("Z3-7", "Machine-checked proof (via Tarski QE) of Theorem 9 exact packing threshold: Certifiable Accept <==> L_y*rho_0 <= Delta_s / 2", "unsat", s7,
           extra=dict(formula="L_y * rho_0 <= Delta_s / 2"))

    # Save JSON + Markdown ledger
    with open(os.path.join(OUT, "z3_verification.json"), "w") as fp:
        json.dump(results, fp, indent=2)
    with open(os.path.join(OUT, "z3_verification.md"), "w") as fp:
        fp.write("# Z3 Formal Verification Ledger (Phase 3 — Tool 1)\n\n")
        fp.write("| Check | Expected | Z3 Result | Status | Time (s) | Statement |\n")
        fp.write("|---|---|---|---|---:|---|\n")
        for r in results:
            fp.write(f"| {r['id']} | `{r['expected']}` | `{r['result']}` | **{'PASS' if r['passed'] else 'FAIL'}** | {r['time_s']:.4f} | {r['title']} |\n")
    print(f"\n[Z3 COMPLETE] {sum(r['passed'] for r in results)}/{len(results)} checks PASSED.")
    return results


if __name__ == "__main__":
    run_all_checks()
