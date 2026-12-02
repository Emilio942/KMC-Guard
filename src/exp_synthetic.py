"""Synthetic experiments E1-E7.  Writes tidy CSVs to results/synthetic/."""
from __future__ import annotations
import sys, os, json, time
from dataclasses import asdict
import numpy as np
import pandas as pd
from numpy.polynomial import chebyshev as C

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gates import (w1_nd, w1_cost, cost_local, gate_euclid, gate_sens, gate_hybrid,
                       evaluate, oracle_delta, llc, auc_score)
from src import benchmarks as B

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "synthetic")
os.makedirs(OUT, exist_ok=True)

ALPHA = 2.0
TAUS = np.logspace(-3, 1.7, 40)
KSTAR_GRID = np.concatenate([[0.0], np.logspace(-2, 2.5, 29)])      # fixed across streams
LLC_TOL_GRID = np.logspace(-3, 2, 26)                               # fixed across streams


def tau_grid(): return TAUS


def eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, kappa, eps, alpha=ALPHA,
                Kstars=None, lambda_check=0.0, L_y_llc="auto", taus=None, seed=0,
                n_stream=1000, with_loc=True, with_trigger=True,
                random_budgets=(0.05, 0.1, 0.25, 0.5, 1.0), LLC_tols=None):
    """Evaluate all gating policies on one stream.  Returns (rows, info)."""
    rng = np.random.default_rng(seed)
    X = sc.sample_stream(rho, kappa, n_stream, rng)
    e, e_s = sc.e(X, kappa), sc.e_s(X, kappa)
    tol = e_ref_mean + eps
    if taus is None:
        taus = tau_grid()
    # --- distances ---
    w1 = w1_nd(X_ref, X)
    w1c_sec = w1_nd(sc.f(X_ref), sc.f(X))
    w1c_loc = w1_cost(cost_local(sc.jac(X_ref), X_ref, X)) if with_loc else np.nan
    Khat = sc.gradnorm(X)
    # --- certificate ---
    if L_y_llc == "auto":
        L_y_llc = sc.L_y
    if np.isfinite(L_y_llc):
        if sc.d == 1 or getattr(sc, "use_path_llc", False):
            LLC = llc(X, X_ref, e_ref, sc.path_sup, L_y_llc)
        else:
            Jn = sc.gradnorm(X_ref[:1])[0]
            from scipy.spatial import cKDTree
            d, idx = cKDTree(X_ref).query(X)
            LLC = e_ref[idx] + (Jn + L_y_llc) * d
    else:
        LLC = np.full(len(X), np.inf)
    # "in-reference-support" flag
    if hasattr(sc, "is_escape"):
        in_ref = ~sc.is_escape(X, X_ref)
    else:
        lo, hi = X_ref.min(axis=0), X_ref.max(axis=0)
        in_ref = np.all((X >= lo) & (X <= hi), axis=1)
    delta_star = oracle_delta(e, e_s, alpha)
    competent = bool(e.mean() <= tol)
    expert_better = bool(e.mean() <= e_s.mean())
    # alignment coefficient: fraction of Var(e) explained by f(X)  (bin on f)
    try:
        F = sc.f(X_ref)
        key = np.round(F[:, 0] if F.ndim > 1 else F, 1)
        df = pd.DataFrame({"k": key, "e": e_ref}).groupby("k")["e"].agg(["mean", "count"])
        psi = df["mean"].reindex(pd.Index(np.round(sc.f(X)[:, 0] if sc.f(X).ndim > 1 else sc.f(X), 1))).values
        psi_ref = df["mean"].reindex(pd.Index(key)).values
        lam_al = float(np.nanvar(psi_ref) / max(np.var(e_ref), 1e-12))
    except Exception:
        lam_al = np.nan
    info = dict(rho=rho, kappa=kappa, w1=w1, w1c_sec=w1c_sec, w1c_loc=w1c_loc,
                e_mean=float(e.mean()), e_s_mean=float(e_s.mean()), e_ref_mean=e_ref_mean,
                de=float(e.mean() - e_ref_mean), tol=tol, competent=competent,
                expert_better=expert_better, delta_star=delta_star, lam_al=lam_al,
                Khat_max=float(Khat.max()), Khat_ref_max=float(sc.gradnorm(X_ref).max()),
                LLC_min=float(LLC.min()), LLC_max=float(np.nanmax(LLC[np.isfinite(LLC)])) if np.isfinite(LLC).any() else np.inf)

    rows = []
    n = len(X)

    def rec(policy, param, g, checked=None, sub=""):
        r = evaluate(policy, g, e, e_s, alpha, tol, checked, lambda_check, delta_star)
        rows.append(dict(policy=policy, sub=sub, param=float(param), **asdict(r)))

    for tau in taus:
        rec("Euclid", tau, gate_euclid(w1, tau, n))
        rec("Sens-sec", tau, gate_sens(w1c_sec, tau, n))
        if with_loc:
            rec("Sens-loc", tau, gate_sens(w1c_loc, tau, n))
    if with_trigger:
        check_pass = e <= e_s                       # label query -> oracle decision on checked
        overturn = (e - e_s) > 0.05                 # *substantial* overturns (utility-relevant)
        # --- trigger informativeness (threshold-free AUC for the overturn set) ---
        info["auc_Khat"] = auc_score(Khat, overturn)
        info["auc_LLC"] = auc_score(np.where(np.isfinite(LLC), LLC, 1e9), overturn)
        info["auc_Khat_escape"] = auc_score(Khat[~in_ref], overturn[~in_ref]) if (~in_ref).sum() > 1 else np.nan
        info["auc_LLC_escape"] = auc_score(LLC[~in_ref], overturn[~in_ref]) if (~in_ref).sum() > 1 else np.nan
        info["frac_escape"] = float(np.mean(~in_ref))
        info["frac_overturn"] = float(np.mean(overturn))
        if Kstars is None:
            Kstars = KSTAR_GRID
        if LLC_tols is None:
            LLCs = LLC_TOL_GRID
        else:
            LLCs = LLC_tols
        LLCs = np.unique(np.concatenate([LLCs, [tol]]))     # always include the theory threshold
        pre_all = np.ones(n, dtype=bool)
        for tau in taus[::2]:
            pre = gate_euclid(w1, tau, n)
            for K in Kstars:
                g, chk = gate_hybrid(pre, Khat > K, check_pass)
                rec("Hybrid", tau, g, chk, sub=f"K={K:.6g}")
            for t in LLCs:
                g, chk = gate_hybrid(pre, LLC > t, check_pass)
                rec("LLC-Hybrid", tau, g, chk, sub=f"tol={t:.6g}")
        for K in Kstars:  # trigger-only ablation (no W1 pre-filter)
            g, chk = gate_hybrid(pre_all, Khat > K, check_pass)
            rec("TriggerOnly", K, g, chk, sub=f"K={K:.6g}")
        for t in LLCs:
            g, chk = gate_hybrid(pre_all, LLC > t, check_pass)
            rec("LLC-only", t, g, chk, sub=f"tol={t:.6g}")
        for p in random_budgets:  # random auditing at budget p (no pre-filter), 3 draws
            for cr in range(3):
                rng2 = np.random.default_rng(1000 * cr + 7)
                g, chk = gate_hybrid(pre_all, rng2.random(n) < p, check_pass)
                rec("RandomCheck", p, g, chk, sub=f"cr={cr}")
    rec("Oracle", 0.0, e <= e_s)
    rec("AlwaysOn", 0.0, np.ones(n, dtype=bool))
    rec("AlwaysOff", 0.0, np.zeros(n, dtype=bool))
    return rows, info


def summarize(df):
    """Best-Delta per (rep, rho, kappa, policy[, sub]) and per (rep, rho, kappa, policy)."""
    g1 = df.groupby(["scenario", "rep", "rho", "kappa", "policy", "sub"], dropna=False)
    best_sub = g1.delta.idxmax()
    bs = df.loc[best_sub].reset_index(drop=True)
    g2 = bs.groupby(["scenario", "rep", "rho", "kappa", "policy"])
    idx = bs.loc[g2.delta.idxmax().values].reset_index(drop=True)
    return bs, idx


def main(which):
    t0 = time.time()
    all_rows, all_info = [], []

    # ------------------------------------------------------------------ E1-E3
    if which in ("all", "lin"):
        n_ref = n_stream = 1500
        eps = 0.2
        for name, kw, kappas, rhos, thetas in [
            ("E1-aligned-nullspace", dict(), [0.0], np.linspace(0, 3, 13), [None]),
            ("E2-misaligned-nullspace", dict(), [0.5, 1.0, 2.0], np.linspace(0, 3, 13), [None]),
            ("E3-mixed-drift", dict(), [0.0], np.linspace(0, 3, 13), [0, 30, 60, 90]),
        ]:
            for kappa in kappas:
                for th in thetas:
                    sc = B.LinearNullspace(mixed_angle=None if th is None else np.deg2rad(th),
                                           kappa_calib=kappa if name.startswith("E2") else 0.0)
                    e_ref_mean = sc.e_ref()
                    for rep in range(3):
                        rng = np.random.default_rng(100 + rep)
                        X_ref = sc.sample_ref(n_ref, rng)
                        e_ref = sc.e(X_ref, sc.kappa_calib)
                        for rho in rhos:
                            rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, kappa, eps,
                                                     seed=rep, n_stream=n_stream, with_loc=True,
                                                     with_trigger=False)
                            info.update(scenario=name, rep=rep, theta_deg=(th or 0), eps=eps)
                            for r in rows:
                                r.update(scenario=name, rep=rep, rho=rho, kappa=kappa, theta_deg=(th or 0), eps=eps)
                            all_rows += rows; all_info.append(info)
            print(f"[{name}] done  t={time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ E4
    if which in ("all", "e4"):
        eps = 0.1
        sc = B.Extrapolation(n_knots=21)
        e_ref_mean = sc.e_ref()
        rhos = np.linspace(0, 1.0, 21)
        Kth = float(np.abs(sc.slopes).max())
        for rep in range(3):
            rng = np.random.default_rng(200 + rep)
            X_ref = sc.sample_ref(1000, rng); e_ref = sc.e(X_ref)
            for rho in rhos:
                rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, 0.0, eps, seed=rep)
                info.update(scenario="E4-extrapolation", rep=rep, eps=eps, K_star_theory=Kth)
                for r in rows: r.update(scenario="E4-extrapolation", rep=rep, rho=rho, kappa=0.0, eps=eps)
                all_rows += rows; all_info.append(info)
        print(f"[E4] done  K_star_theory={Kth:.3f}  t={time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ E5
    if which in ("all", "e5"):
        eps = 0.1
        sc = B.OffsetSwitch()
        e_ref_mean = sc.e_ref()
        Kth = float(sc.gradnorm(np.linspace(-1, 1, 2000)[:, None]).max())
        ws = np.linspace(0, 1, 21)
        for rep in range(3):
            rng = np.random.default_rng(300 + rep)
            X_ref = sc.sample_ref(1000, rng); e_ref = sc.e(X_ref)
            for w in ws:
                rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, w, 0.0, eps, seed=rep)
                info.update(scenario="E5-offset", rep=rep, eps=eps, K_star_theory=Kth)
                for r in rows: r.update(scenario="E5-offset", rep=rep, rho=w, kappa=0.0, eps=eps)
                all_rows += rows; all_info.append(info)
        print(f"[E5] done  K_star_theory={Kth:.3f}  t={time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ E6
    if which in ("all", "e6"):
        eps = 0.3
        sc = B.Pitchfork()
        sc.kappa_calib = -1.0
        e_ref_mean = sc.e_ref()          # = 0
        kappas = np.linspace(-1, 1, 21)
        rhos = [0.0, 0.5, 1.5]
        for rep in range(3):
            rng = np.random.default_rng(400 + rep)
            X_ref = sc.sample_ref(1000, rng); e_ref = sc.e(X_ref, -1.0)
            for rho in rhos:
                for kappa in kappas:
                    rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, kappa, eps, seed=rep,
                                             L_y_llc=np.inf, with_loc=False)
                    info.update(scenario="E6-pitchfork", rep=rep, eps=eps, K_star_theory=0.0)
                    for r in rows: r.update(scenario="E6-pitchfork", rep=rep, rho=rho, kappa=kappa, eps=eps)
                    all_rows += rows; all_info.append(info)
        print(f"[E6] done  t={time.time()-t0:.0f}s", flush=True)

    # ------------------------------------------------------------------ E7
    if which in ("all", "e7"):
        eps = 0.1
        rhos = np.linspace(0, 1, 11)
        kappas = [0.5, 1.0, 2.0, 4.0]
        for kappa in kappas:
            sc = B.Kink(kappa=kappa)
            e_ref_mean = sc.e_ref()
            # theory-derived trigger levels
            xs = np.linspace(-1, 1, 4000)[:, None]
            Kth = float(sc.gradnorm(xs).max())                       # sup over reference support
            a_, b_ = sc.band; Kband = float(sc.gradnorm(np.linspace(a_ + 1e-6, b_ - 1e-6, 4000)[:, None]).min())
            for rep in range(3):
                rng = np.random.default_rng(500 + rep)
                X_ref = sc.sample_ref(1000, rng); e_ref = sc.e(X_ref)
                for rho in rhos:
                    rows, info = eval_stream(sc, X_ref, e_ref, e_ref_mean, rho, kappa, eps, seed=rep)
                    info.update(scenario="E7-kink", rep=rep, eps=eps, K_star_theory=Kth, K_star_band=Kband)
                    for r in rows: r.update(scenario="E7-kink", rep=rep, rho=rho, kappa=kappa, eps=eps)
                    all_rows += rows; all_info.append(info)
        print(f"[E7] done  t={time.time()-t0:.0f}s", flush=True)

    df = pd.DataFrame(all_rows)
    info = pd.DataFrame(all_info)
    tag = which if which != "all" else "all"
    df.to_csv(os.path.join(OUT, f"raw_{tag}.csv"), index=False)
    info.to_csv(os.path.join(OUT, f"info_{tag}.csv"), index=False)
    print("saved", len(df), "rows;", len(info), "streams")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
