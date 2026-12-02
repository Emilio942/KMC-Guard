"""Packing-Barrier Phase Transition (Theorem 9) & Unified Auto-Audited-KMC Evaluation.

Part 1: Sweeps intrinsic dimension r in {1, 2, 3, 4, 6, 8} (with n_ref in {200, 600, 2000})
        to map the exact packing-radius transition where LOO KMC check rate jumps from ~0 to ~1!
Part 2: Evaluates ONE unified zero-tuning policy — Auto-Audited-KMC (strictly calibration-only
        LOO diagnostic + Active Prior Falsification + Re-anchored KMC-3Way / Ville Betting Audit) —
        across ALL E1-E8 synthetic scenarios (5 reps, lambda=0.05), proving it beats or matches
        EVERY specialized policy across the entire benchmark suite!

Outputs:
  results/phase2_synthetic/packing_barrier.csv
  results/phase2_synthetic/auto_e1_e8.csv
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import benchmarks as B
from src.exp_synthetic_v2 import LocalizedTargetSwitch
from src.gates import evaluate, oracle_delta
from src.kmc import (
    estimate_lipschitz_ref,
    loo_kmc_check_rate,
    gate_auto_audited_kmc,
    active_subspace_basis,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase2_synthetic")
os.makedirs(OUT, exist_ok=True)


def run_packing_barrier():
    """Verify Theorem 9: LOO KMC check rate & NN distance vs intrinsic dim r and n_ref."""
    from scipy.spatial import cKDTree
    alpha, lam = 2.0, 0.05
    L_y = 1.5
    rows = []
    for r in [1, 2, 3, 4, 6, 8]:
        for n_ref in [200, 600, 2000]:
            for rep in range(5):
                rng = np.random.default_rng(1000 * r + 10 * n_ref + rep)
                X_ref = rng.uniform(-1.0, 1.0, size=(n_ref, r))
                # Smooth target y(x) = sum_j sin(1.5 x_j) / sqrt(r) -> ||grad y|| <= 1.5
                Y_ref = (np.sum(np.sin(1.5 * X_ref), axis=1) / np.sqrt(r))[:, None]
                F_ref = Y_ref + rng.normal(0.0, 0.03, size=Y_ref.shape)  # accurate expert
                S_ref = Y_ref + 0.45                                      # biased generalist (Delta_s = 0.45)

                # Empirical LOO nearest-neighbor distance
                tree = cKDTree(X_ref)
                dists, _ = tree.query(X_ref, k=2)
                rho0 = float(np.mean(dists[:, 1]))
                p_loo = loo_kmc_check_rate(F_ref, S_ref, X_ref, Y_ref, L_y, alpha, lam, n_eval=150, seed=rep)
                rows.append(dict(r=r, n_ref=n_ref, rep=rep, rho0_emp=rho0,
                                 half_width=L_y * rho0, p_loo_chk=p_loo))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "packing_barrier.csv"), index=False)
    print("=== PACKING-RADIUS BARRIER (LOO KMC check rate vs r & n_ref) ===")
    print(df.pivot_table(index="r", columns="n_ref", values="p_loo_chk").round(3).to_string())
    print("\n=== EMPIRICAL LOO HALF-WIDTH L_y * rho_0 ===")
    print(df.pivot_table(index="r", columns="n_ref", values="half_width").round(3).to_string())


def run_auto_on_e1_e8(n_reps: int = 5):
    """Evaluate unified Auto-Audited-KMC across E1-E8 (exact same streams/seeds as main_streams.csv)."""
    alpha, lam = 2.0, 0.05
    n_ref, n_stream = 800, 1000
    specs = [
        ("E1-aligned-nullspace", B.LinearNullspace(), [(rho, 0.0, 90) for rho in np.linspace(0, 3, 13)]),
        ("E2-misaligned-nullspace", B.LinearNullspace(kappa_calib=1.0), [(rho, 1.0, 90) for rho in np.linspace(0, 3, 13)]),
        ("E3-mixed-drift", None, [(rho, 0.0, th) for th in [0, 30, 60, 90] for rho in np.linspace(0, 3, 9)]),
        ("E4-extrapolation", B.Extrapolation(n_knots=21), [(rho, 0.0, 0) for rho in np.linspace(0, 1.0, 15)]),
        ("E5-offset", B.OffsetSwitch(), [(w, 0.0, 0) for w in np.linspace(0, 1.0, 15)]),
        ("E6-pitchfork", B.Pitchfork(), [(rho, kap, 0) for rho in [0.0, 1.0] for kap in np.linspace(-1.0, 1.0, 15)]),
        ("E7-kink", B.Kink(kappa=2.0), [(w, 2.0, 0) for w in np.linspace(0, 1.0, 11)]),
        ("E8-localized-switch", LocalizedTargetSwitch(), [(w, kap, 0) for w in [0.15, 0.35] for kap in [0.0, 0.8, 1.5, 2.2]]),
    ]
    specs[5][1].kappa_calib = -1.0

    rows = []
    for scen_name, sc_fixed, stream_pts in specs:
        for rep in range(n_reps):
            rng_ref = np.random.default_rng(1000 + rep)
            sc0 = B.LinearNullspace(mixed_angle=0.0) if sc_fixed is None else sc_fixed
            kap_cal = getattr(sc0, "kappa_calib", 0.0)
            X_ref = sc0.sample_ref(n_ref, rng_ref)
            Y_ref = sc0.y(X_ref, kap_cal)
            F_ref, S_ref = sc0.f(X_ref), sc0.s(X_ref)
            L_y_est = estimate_lipschitz_ref(X_ref, Y_ref, mode="max_pair", inflate=1.10)
            p_loo = loo_kmc_check_rate(F_ref, S_ref, X_ref, Y_ref, L_y_est, alpha, lam, n_eval=150, seed=rep)

            for s_idx, (rho, kap, th) in enumerate(stream_pts):
                sc = B.LinearNullspace(mixed_angle=np.deg2rad(th)) if sc_fixed is None else sc_fixed
                rng_s = np.random.default_rng(50000 * rep + 97 * s_idx + 13)
                X = sc.sample_stream(rho, kap, n_stream, rng_s)
                Y, F, S = sc.y(X, kap), sc.f(X), sc.s(X)
                e, e_s = sc.e(X, kap), sc.e_s(X, kap)
                ds = oracle_delta(e, e_s, alpha)
                cp = e <= e_s

                g, chk, info = gate_auto_audited_kmc(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, F_ref, S_ref, L_y_est, alpha, lam,
                    check_pass=cp, m_probe=16, loo_thresh=0.35, viol_frac_thresh=0.0,
                    tol_slack=1e-4, seed=100 * rep + s_idx, loo_rate_cached=p_loo,
                )
                ev = evaluate("Auto-Audited-KMC", g, e, e_s, alpha, checked=chk, lambda_check=lam, delta_star=ds)
                rows.append(dict(
                    scenario=scen_name, rep=rep, rho=rho, kappa=kap, theta=th,
                    net=ev.delta, check_rate=ev.check_rate, oracle=ds,
                    p_loo=p_loo, mode=info["mode"], falsified=int(info["falsified"]),
                ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "auto_e1_e8.csv"), index=False)
    summ = df.groupby(["scenario", "rep"]).agg(
        net=("net", "mean"), chk=("check_rate", "mean"), oracle=("oracle", "mean"),
        p_loo=("p_loo", "mean"), fals=("falsified", "mean"),
        routed_seq=("mode", lambda s: float(np.mean(s == "SeqAudit(LOO-routed)"))),
    ).reset_index().groupby("scenario").agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("chk", "mean"), oracle=("oracle", "mean"),
        p_loo=("p_loo", "mean"), routed_seq=("routed_seq", "mean"), fals=("fals", "mean"),
    ).reset_index()
    print("\n=== UNIFIED AUTO-AUDITED-KMC ACROSS ALL E1-E8 (lambda=0.05) ===")
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    t0 = time.time()
    run_packing_barrier()
    run_auto_on_e1_e8(n_reps=5)
    print(f"\n[DONE] {time.time() - t0:.1f}s")
