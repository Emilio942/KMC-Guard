"""Phase 2 Synthetic Research Suite (E1-E8 + Ablations + Sensitivity + Noise).

Outputs tidy CSVs to results/phase2_synthetic/:
  - main_streams.csv       : per-stream evaluations across E1-E8 (5 reps, 3 lambdas)
  - main_summary.csv       : scenario x policy summary (calibration-only vs oracle-tuned)
  - hierarchy.csv          : 4-level certificate tightness hierarchy (E4, E5, E7)
  - ly_sensitivity.csv     : misspecified L_y sweep (0.25x .. 4.0x)
  - noise_imperfect.csv    : label noise sigma & imperfect check flip-rate eta sweeps
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import benchmarks as B
from src.gates import w1_nd, gate_euclid, gate_sens, gate_hybrid, evaluate, oracle_delta, llc
from src.kmc import (
    estimate_lipschitz_ref,
    estimate_noise_sigma_ref,
    certificate_hierarchy_1d,
    advantage_extrema_nd,
    gate_kmc_3way,
    gate_sequential_audit,
    gate_audited_kmc_3way,
    calibrate_ref_thresholds,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase2_synthetic")
os.makedirs(OUT, exist_ok=True)

ALPHA = 2.0
LAMBDAS = [0.01, 0.05, 0.20]
TAUS_GRID = np.logspace(-3, 1.7, 35)
LLC_GRID = np.logspace(-3, 2.0, 25)


# ---------------------------------------------------------------------------
# E8: Adversarial Failure Mode — Spatially Localized Target-Side Switch
# ---------------------------------------------------------------------------
class LocalizedTargetSwitch(B.Scenario):
    """E8: Target switches ONLY on a localized island [0.3, 0.7] inside [-1, 1].
    y(x; kappa) = sin(3x) + kappa * 1[x in [0.3, 0.7]].
    Expert f(x) = sin(3x) (exact at kappa=0). Static s(x) = sin(3x) + 0.55 (biased generalist,
    beats expert on the switched island when kappa > 1.1, worse elsewhere).
    Stream: (1-w) U[-1,1] + w U[0.3, 0.7], rho := w, kappa in [0, 2.5].
    """
    d, m = 1, 1
    L_y = float("inf")
    name = "E8-localized-switch"

    def __init__(self, island=(0.3, 0.7), s_bias=0.55):
        self.island = island
        self.s_bias = s_bias
        self.kappa_calib = 0.0

    def f(self, X):
        return np.sin(3.0 * np.asarray(X).ravel())[:, None]

    def jac(self, X):
        return (3.0 * np.cos(3.0 * np.asarray(X).ravel()))[:, None, None]

    def y(self, X, kappa=0.0):
        x = np.asarray(X).ravel()
        in_isl = (x >= self.island[0]) & (x <= self.island[1])
        return (np.sin(3.0 * x) + kappa * in_isl.astype(float))[:, None]

    def s(self, X):
        return (np.sin(3.0 * np.asarray(X).ravel()) + self.s_bias)[:, None]

    def sample_ref(self, n, rng):
        return rng.uniform(-1.0, 1.0, (n, 1))

    def sample_stream(self, rho, kappa, n, rng):
        w = rho
        k = rng.binomial(n, w)
        X = np.empty((n, 1))
        a, b = self.island
        X[:k] = rng.uniform(a, b, (k, 1))
        X[k:] = rng.uniform(-1.0, 1.0, (n - k, 1))
        return X


def _compute_llc(sc, X, X_ref, e_ref, L_y_use):
    if not np.isfinite(L_y_use):
        return np.full(len(X), np.inf)
    if sc.d == 1:
        return llc(X, X_ref, e_ref, sc.path_sup, L_y_use)
    from scipy.spatial import cKDTree
    Jn = float(sc.gradnorm(X_ref[:1])[0])
    d, idx = cKDTree(X_ref).query(X)
    return e_ref[idx] + (Jn + L_y_use) * d


def _best_global_sweep(records: list[dict], policy_name: str, lam: float, group_cols=("scenario",)):
    """Select ONE best threshold per group over the sweep (Phase 1 oracle-tuned upper bound)."""
    df = pd.DataFrame(records)
    df["net"] = df["delta"] - lam * df["check_rate"]
    keys = [*group_cols, "param"]
    m = df.groupby(keys, dropna=False)["net"].mean().reset_index()
    best_idx = m.groupby([*group_cols])["net"].idxmax()
    best = m.loc[best_idx, keys]
    out = df.merge(best, on=keys)
    out["policy"] = policy_name
    return out


# ---------------------------------------------------------------------------
# Part A: Full E1-E8 Comparison (Strict Calibration-Only vs Oracle-Tuned)
# ---------------------------------------------------------------------------
def run_main_suite(n_reps: int = 5):
    t0 = time.time()
    n_ref, n_stream = 800, 1000
    rows_direct = []
    # Keep raw threshold grids for computing honest Phase-1 BestGlobal reference baselines
    raw_euclid, raw_sens, raw_llc = [], [], []

    # Define scenario sweep specs
    specs = []
    # E1: aligned nullspace (d=4, m=2)
    specs.append(("E1-aligned-nullspace", B.LinearNullspace(), 0.2,
                  [(rho, 0.0, 90) for rho in np.linspace(0, 3, 13)], 1.0))
    # E2: misaligned nullspace (kappa=1.0)
    specs.append(("E2-misaligned-nullspace", B.LinearNullspace(kappa_calib=1.0), 0.2,
                  [(rho, 1.0, 90) for rho in np.linspace(0, 3, 13)], 1.0))
    # E3: mixed drift (theta in {0, 30, 60, 90})
    e3_pts = [(rho, 0.0, th) for th in [0, 30, 60, 90] for rho in np.linspace(0, 3, 9)]
    specs.append(("E3-mixed-drift", None, 0.2, e3_pts, 1.0))
    # E4: ReLU extrapolation
    specs.append(("E4-extrapolation", B.Extrapolation(n_knots=21), 0.1,
                  [(rho, 0.0, 0) for rho in np.linspace(0, 1.0, 15)], 1.0))
    # E5: Offset switch
    specs.append(("E5-offset", B.OffsetSwitch(), 0.1,
                  [(w, 0.0, 0) for w in np.linspace(0, 1.0, 15)], 1.0))
    # E6: Pitchfork bifurcation (target-side switch)
    sc6 = B.Pitchfork(); sc6.kappa_calib = -1.0
    specs.append(("E6-pitchfork", sc6, 0.3,
                  [(rho, kap, 0) for rho in [0.0, 1.0] for kap in np.linspace(-1.0, 1.0, 15)], 1.0))
    # E7: Expert-side kink (kappa=2.0)
    specs.append(("E7-kink", B.Kink(kappa=2.0), 0.1,
                  [(w, 2.0, 0) for w in np.linspace(0, 1.0, 11)], 1.0))
    # E8: Spatially localized target-side switch (adversarial stress test!)
    specs.append(("E8-localized-switch", LocalizedTargetSwitch(), 0.15,
                  [(w, kap, 0) for w in [0.15, 0.35] for kap in [0.0, 0.8, 1.5, 2.2]], 1.0))

    for scen_name, sc_fixed, eps, stream_pts, _ in specs:
        for rep in range(n_reps):
            rng_ref = np.random.default_rng(1000 + rep)
            sc0 = B.LinearNullspace(mixed_angle=0.0) if sc_fixed is None else sc_fixed
            kap_cal = getattr(sc0, "kappa_calib", 0.0)
            X_ref = sc0.sample_ref(n_ref, rng_ref)
            Y_ref = sc0.y(X_ref, kap_cal)
            F_ref = sc0.f(X_ref)
            e_ref = sc0.e(X_ref, kap_cal)
            e_ref_mean = float(np.mean(e_ref))
            K_ref = float(sc0.gradnorm(X_ref).max())

            # Strictly data-driven L_y estimated from D_ref ONLY (with 1.1x safety factor)
            L_y_est = estimate_lipschitz_ref(X_ref, Y_ref, mode="max_pair", inflate=1.10)
            # True prior L_y (note: for E2 linear nullspace, exact Lip of y is finite: compute exact)
            if scen_name.startswith("E1") or scen_name.startswith("E3"):
                L_y_true = float(3.0 + sc0.beta / (4.0 * sc0.w))  # exact: 3 + beta/(4w) = 5.5
            elif scen_name.startswith("E2"):
                L_y_true = float(np.sqrt((3.0 + sc0.beta / (4.0 * sc0.w)) ** 2 + 1.0 ** 2))
            else:
                L_y_true = float(sc0.L_y)

            # Calibration-only thresholds (NO test peeking!)
            cal = calibrate_ref_thresholds(X_ref, F_ref, e_ref, eps, K_ref,
                                           L_y_true if np.isfinite(L_y_true) else L_y_est,
                                           n_boot=10, seed=rep)

            for s_idx, (rho, kap, th) in enumerate(stream_pts):
                sc = B.LinearNullspace(mixed_angle=np.deg2rad(th)) if sc_fixed is None else sc_fixed
                rng_s = np.random.default_rng(50000 * rep + 97 * s_idx + 13)
                X = sc.sample_stream(rho, kap, n_stream, rng_s)
                Y = sc.y(X, kap)
                F, S = sc.f(X), sc.s(X)
                e, e_s = sc.e(X, kap), sc.e_s(X, kap)
                ds = oracle_delta(e, e_s, ALPHA)
                tol = e_ref_mean + eps
                check_pass = e <= e_s

                # Distances (exact OT)
                w1 = w1_nd(X_ref, X)
                w1c = w1_nd(F_ref, F)

                # LLC (using L_y_true if finite else L_y_est for calibration-only LLC)
                LLC_true = _compute_llc(sc, X, X_ref, e_ref, L_y_true)
                LLC_est = _compute_llc(sc, X, X_ref, e_ref, L_y_est)

                # Record grid sweeps for oracle-tuned baselines (lambda-independent raw delta + check_rate)
                for tau in TAUS_GRID:
                    re = evaluate("Euclid", gate_euclid(w1, tau, n_stream), e, e_s, ALPHA, tol, delta_star=ds)
                    raw_euclid.append(dict(scenario=scen_name, rep=rep, rho=rho, kappa=kap, theta=th,
                                           param=tau, delta=re.delta, check_rate=0.0, gap=re.gap,
                                           fn_mass=re.fn_mass, fp_mass=re.fp_mass))
                    rs = evaluate("Sens", gate_sens(w1c, tau, n_stream), e, e_s, ALPHA, tol, delta_star=ds)
                    raw_sens.append(dict(scenario=scen_name, rep=rep, rho=rho, kappa=kap, theta=th,
                                         param=tau, delta=rs.delta, check_rate=0.0, gap=rs.gap,
                                         fn_mass=rs.fn_mass, fp_mass=rs.fp_mass))
                for t_llc in np.unique(np.append(LLC_GRID, tol)):
                    g_l, c_l = gate_hybrid(np.ones(n_stream, dtype=bool), LLC_true > t_llc, check_pass)
                    rl = evaluate("LLC", g_l, e, e_s, ALPHA, tol, checked=c_l, lambda_check=0.0, delta_star=ds)
                    raw_llc.append(dict(scenario=scen_name, rep=rep, rho=rho, kappa=kap, theta=th,
                                        param=t_llc, delta=rl.delta, check_rate=rl.check_rate, gap=rl.gap,
                                        fn_mass=rl.fn_mass, fp_mass=rl.fp_mass))

                # Evaluate ALL calibration-only / parameter-free policies for each lambda
                for lam in LAMBDAS:
                    def add_pol(pname, g_p, chk_p=None, extra=None):
                        ev = evaluate(pname, g_p, e, e_s, ALPHA, tol, checked=chk_p,
                                      lambda_check=lam, delta_star=ds)
                        row = dict(scenario=scen_name, rep=rep, rho=rho, kappa=kap, theta=th,
                                   lam=lam, policy=pname, net=ev.delta,
                                   gross=ev.delta + lam * ev.check_rate,
                                   check_rate=ev.check_rate, gap=ev.gap,
                                   fn_mass=ev.fn_mass, fp_mass=ev.fp_mass,
                                   coverage=ev.coverage, oracle=ds)
                        if extra:
                            row.update(extra)
                        rows_direct.append(row)

                    # Oracle & trivial
                    add_pol("Oracle", check_pass)
                    add_pol("AlwaysOn", np.ones(n_stream, dtype=bool))
                    add_pol("AlwaysOff", np.zeros(n_stream, dtype=bool))

                    # Calibration-only baselines
                    add_pol("Euclid-Cal", gate_euclid(w1, cal["tau_W_cal"], n_stream))
                    add_pol("Sens-Cal", gate_sens(w1c, cal["tau_c_cal"], n_stream))
                    g_lc, c_lc = gate_hybrid(np.ones(n_stream, dtype=bool), LLC_est > cal["llc_tol_cal"], check_pass)
                    add_pol("LLC-Cal", g_lc, c_lc)

                    # KMC-2Way (ablation: exact KMC, no certifiable reject, true L_y)
                    g2, c2, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_true, ALPHA, lam,
                                                    check_pass, allow_reject=False)
                    add_pol("KMC-2Way", g2, c2)

                    # KMC-3Way (true L_y, zero tuning!)
                    g3, c3, act3, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_true, ALPHA, lam,
                                                       check_pass, allow_reject=True)
                    add_pol("KMC-3Way", g3, c3, extra=dict(cert_rej=float(np.mean(act3 == 0))))

                    # KMC-3Way-Est (STRICTLY data-driven L_y_est, zero oracle prior!)
                    g3e, c3e, act3e, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_est, ALPHA, lam,
                                                          check_pass, allow_reject=True)
                    add_pol("KMC-3Way-Est", g3e, c3e, extra=dict(cert_rej=float(np.mean(act3e == 0))))

                    # Pure Sequential Ville Audit
                    gsq, csq, _ = gate_sequential_audit(e, e_s, ALPHA, lam, check_pass=check_pass,
                                                        seed=100 * rep + s_idx)
                    add_pol("SeqAudit", gsq, csq)

                    # Audited-KMC (Dual-Channel: data-driven L_y_est + probe m=16 + active falsification + reanchor!)
                    ga, ca, ia = gate_audited_kmc_3way(F, S, X, Y, e, e_s, X_ref, Y_ref, L_y_est,
                                                       ALPHA, lam, check_pass=check_pass, m_probe=16,
                                                       reanchor=True, seed=100 * rep + s_idx)
                    add_pol("Audited-KMC", ga, ca, extra=dict(falsified=int(ia["falsified"])))

                    # Ablation: Audited-KMC WITHOUT re-anchoring
                    gan, can, ian = gate_audited_kmc_3way(F, S, X, Y, e, e_s, X_ref, Y_ref, L_y_est,
                                                          ALPHA, lam, check_pass=check_pass, m_probe=16,
                                                          reanchor=False, seed=100 * rep + s_idx)
                    add_pol("Audited-KMC-NoReanchor", gan, can, extra=dict(falsified=int(ian["falsified"])))

        print(f"[Part A] {scen_name} done ({time.time()-t0:.1f}s)", flush=True)

    df_direct = pd.DataFrame(rows_direct)
    # Add oracle-tuned BestGlobal baselines for each lambda
    extra_bg = []
    for lam in LAMBDAS:
        for raw, name in [(raw_euclid, "Euclid-OracleTuned"),
                          (raw_sens, "Sens-OracleTuned"),
                          (raw_llc, "LLC-OracleTuned")]:
            bg = _best_global_sweep(raw, name, lam, group_cols=("scenario",))
            bg["lam"] = lam
            bg["gross"] = bg["delta"]
            extra_bg.append(bg[["scenario", "rep", "rho", "kappa", "theta", "lam", "policy",
                                "net", "gross", "check_rate", "gap", "fn_mass", "fp_mass"]])
    df_all = pd.concat([df_direct] + extra_bg, ignore_index=True)
    df_all.to_csv(os.path.join(OUT, "main_streams.csv"), index=False)

    # Summary table (mean and SE over replicates)
    rep_means = df_all.groupby(["scenario", "lam", "policy", "rep"]).agg(
        net=("net", "mean"), check_rate=("check_rate", "mean"),
        fn_mass=("fn_mass", "mean"), fp_mass=("fp_mass", "mean"),
        falsified=("falsified", "mean"), cert_rej=("cert_rej", "mean"),
    ).reset_index()

    summ = rep_means.groupby(["scenario", "lam", "policy"]).agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("check_rate", "mean"), fn_mean=("fn_mass", "mean"), fp_mean=("fp_mass", "mean"),
        fals_rate=("falsified", "mean"), cert_rej=("cert_rej", "mean"),
    ).reset_index()

    # Compute gap closure vs Euclid-OracleTuned (conservative!) AND vs Euclid-Cal
    gc_ot, gc_cal = [], []
    for _, r in summ.iterrows():
        sub = summ[(summ.scenario == r.scenario) & (summ.lam == r.lam)]
        orc = sub.loc[sub.policy == "Oracle", "net_mean"].iloc[0]
        e_ot = sub.loc[sub.policy == "Euclid-OracleTuned", "net_mean"].iloc[0]
        e_cl = sub.loc[sub.policy == "Euclid-Cal", "net_mean"].iloc[0]
        gc_ot.append((r.net_mean - e_ot) / (orc - e_ot) if (orc - e_ot) > 1e-9 else np.nan)
        gc_cal.append((r.net_mean - e_cl) / (orc - e_cl) if (orc - e_cl) > 1e-9 else np.nan)
    summ["gc_vs_euclid_ot"] = gc_ot
    summ["gc_vs_euclid_cal"] = gc_cal
    summ.to_csv(os.path.join(OUT, "main_summary.csv"), index=False)
    print("\n=== PART A SUMMARY (lambda = 0.05) ===")
    s05 = summ[np.isclose(summ.lam, 0.05)]
    for scen, g in s05.groupby("scenario"):
        print(f"\n--- {scen} ---")
        cols = ["policy", "net_mean", "net_se", "chk_mean", "gc_vs_euclid_ot", "gc_vs_euclid_cal", "fals_rate"]
        print(g[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ---------------------------------------------------------------------------
# Part B: 4-Level Certificate Tightness Hierarchy (Theorem 3')
# ---------------------------------------------------------------------------
def run_hierarchy_check(n_reps: int = 5):
    rows = []
    configs = [
        ("E4-extrapolation", B.Extrapolation(21), [0.2, 0.5, 0.8, 1.0]),
        ("E5-offset", B.OffsetSwitch(), [0.2, 0.5, 0.8]),
        ("E7-kink", B.Kink(kappa=2.0), [0.2, 0.5, 0.8]),
    ]
    for name, sc, rhos in configs:
        for rep in range(n_reps):
            rng = np.random.default_rng(7000 + rep)
            X_ref = sc.sample_ref(800, rng)
            Y_ref = sc.y(X_ref, getattr(sc, "kappa_calib", 0.0))
            F_ref = sc.f(X_ref)
            for rho in rhos:
                X = sc.sample_stream(rho, getattr(sc, "kappa_calib", 0.0), 1000, rng)
                F = sc.f(X)
                e = sc.e(X)
                h = certificate_hierarchy_1d(F, X, X_ref, F_ref, Y_ref, sc.path_sup, sc.L_y)
                rows.append(dict(
                    scenario=name, rep=rep, rho=rho,
                    e_mean=float(e.mean()), kmc_mean=float(h["kmc"].mean()),
                    sec_all_mean=float(h["sec_all"].mean()), sec_1nn_mean=float(h["sec_1nn"].mean()),
                    sec_f_1nn_mean=float(h["sec_f_1nn"].mean()), llc_mean=float(h["llc"].mean()),
                    e_q95=float(np.quantile(e, 0.95)), kmc_q95=float(np.quantile(h["kmc"], 0.95)),
                    llc_q95=float(np.quantile(h["llc"], 0.95)),
                    ratio_llc_kmc_mean=float(h["llc"].mean() / max(h["kmc"].mean(), 1e-12)),
                    ratio_llc_kmc_q95=float(np.quantile(h["llc"], 0.95) / max(np.quantile(h["kmc"], 0.95), 1e-12)),
                    sound_kmc=float(np.mean(e <= h["kmc"] + 1e-10)),
                    hierarchy_exact=float(np.mean(
                        (e <= h["kmc"] + 1e-10)
                        & (h["kmc"] <= h["sec_all"] + 1e-10)
                        & (h["sec_all"] <= h["sec_1nn"] + 1e-10)
                        & (h["sec_1nn"] <= h["sec_f_1nn"] + 1e-10)
                        & (h["sec_f_1nn"] <= h["llc"] + 1e-6)
                    )),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "hierarchy.csv"), index=False)
    print("\n=== PART B: CERTIFICATE HIERARCHY ===")
    print(df.groupby("scenario")[["e_mean", "kmc_mean", "sec_all_mean", "sec_1nn_mean", "llc_mean",
                                  "ratio_llc_kmc_mean", "ratio_llc_kmc_q95", "hierarchy_exact"]].mean().round(4).to_string())


# ---------------------------------------------------------------------------
# Part C: Misspecified L_y Sensitivity Sweep (0.25x .. 4.0x)
# ---------------------------------------------------------------------------
def run_ly_sensitivity(n_reps: int = 5):
    mults = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
    lam = 0.05
    configs = [
        ("E4-extrapolation", B.Extrapolation(21), np.linspace(0.2, 1.0, 5)),
        ("E5-offset", B.OffsetSwitch(), np.linspace(0.2, 0.8, 4)),
        ("E7-kink", B.Kink(kappa=2.0), np.linspace(0.2, 0.8, 4)),
    ]
    rows = []
    for name, sc, rhos in configs:
        for rep in range(n_reps):
            rng = np.random.default_rng(8000 + rep)
            X_ref = sc.sample_ref(800, rng)
            Y_ref = sc.y(X_ref)
            e_ref = sc.e(X_ref)
            tol = float(e_ref.mean()) + 0.1
            for rho in rhos:
                X = sc.sample_stream(rho, 0.0, 1000, rng)
                Y, F, S = sc.y(X), sc.f(X), sc.s(X)
                e, e_s = sc.e(X), sc.e_s(X)
                ds = oracle_delta(e, e_s, ALPHA)
                cp = e <= e_s
                for m in mults:
                    L_use = m * sc.L_y
                    # Pure KMC-3Way
                    g3, c3, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_use, ALPHA, lam, cp)
                    ev3 = evaluate("KMC-3Way", g3, e, e_s, ALPHA, tol, checked=c3, lambda_check=lam, delta_star=ds)
                    # Audited-KMC (self-detects underestimated L_y!)
                    ga, ca, ia = gate_audited_kmc_3way(F, S, X, Y, e, e_s, X_ref, Y_ref, L_use,
                                                       ALPHA, lam, check_pass=cp, m_probe=16, seed=rep)
                    eva = evaluate("Audited-KMC", ga, e, e_s, ALPHA, tol, checked=ca, lambda_check=lam, delta_star=ds)
                    # LLC-Cal
                    L_val = _compute_llc(sc, X, X_ref, e_ref, L_use)
                    gl, cl = gate_hybrid(np.ones(len(X), dtype=bool), L_val > tol, cp)
                    evl = evaluate("LLC-Cal", gl, e, e_s, ALPHA, tol, checked=cl, lambda_check=lam, delta_star=ds)

                    for pol, ev, fals in [("KMC-3Way", ev3, 0), ("Audited-KMC", eva, int(ia["falsified"])),
                                          ("LLC-Cal", evl, 0)]:
                        rows.append(dict(scenario=name, rep=rep, rho=rho, L_mult=m, policy=pol,
                                         net=ev.delta, oracle=ds, check_rate=ev.check_rate,
                                         fn_mass=ev.fn_mass, falsified=fals))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "ly_sensitivity.csv"), index=False)
    print("\n=== PART C: MISSPECIFIED L_y SENSITIVITY (net Delta & falsification) ===")
    piv = df.pivot_table(index=["scenario", "policy"], columns="L_mult", values="net")
    print(piv.round(4).to_string())


# ---------------------------------------------------------------------------
# Part D: Label Noise (sigma) & Imperfect Residual Checks (flip rate eta)
# ---------------------------------------------------------------------------
def run_noise_and_imperfect_checks(n_reps: int = 5):
    lam = 0.05
    configs = [
        ("E4-extrapolation", B.Extrapolation(21), [0.4, 0.8]),
        ("E5-offset", B.OffsetSwitch(), [0.3, 0.7]),
        ("E7-kink", B.Kink(kappa=2.0), [0.3, 0.7]),
    ]
    rows = []

    # D1: Imperfect residual checks (flip probability eta in {0, 0.05, 0.15, 0.25})
    for eta in [0.0, 0.05, 0.15, 0.25]:
        for name, sc, rhos in configs:
            for rep in range(n_reps):
                rng = np.random.default_rng(9000 + rep)
                X_ref = sc.sample_ref(800, rng); Y_ref = sc.y(X_ref); e_ref = sc.e(X_ref)
                tol = float(e_ref.mean()) + 0.1
                for rho in rhos:
                    X = sc.sample_stream(rho, 0.0, 1000, rng)
                    Y, F, S = sc.y(X), sc.f(X), sc.s(X)
                    e, e_s = sc.e(X), sc.e_s(X)
                    ds = oracle_delta(e, e_s, ALPHA)
                    true_pass = e <= e_s
                    flips = rng.random(len(X)) < eta
                    noisy_pass = np.where(flips, ~true_pass, true_pass)

                    # Naive KMC-3Way (treats check as perfect, lam_eff=lam)
                    g_n, c_n, _, Mp, Mm = gate_kmc_3way(F, S, X, X_ref, Y_ref, sc.L_y, ALPHA, lam, noisy_pass)
                    ev_n = evaluate("KMC-3Way-Naive", g_n, e, e_s, ALPHA, tol, checked=c_n, lambda_check=lam, delta_star=ds)

                    # Noise-Aware Minimax KMC-3Way: reg_chk = lam + eta * max(|M+|, |M-|)
                    reg_f = np.maximum(-Mm, 0.0)
                    reg_s = np.maximum(Mp, 0.0)
                    reg_c = lam + eta * np.maximum(np.abs(Mp), np.abs(Mm))
                    best = np.argmin(np.stack([reg_f, reg_s, reg_c], axis=1), axis=1)
                    act = np.where(best == 0, 1, np.where(best == 1, 0, 2))
                    c_na = act == 2
                    g_na = (act == 1) | (c_na & noisy_pass)
                    ev_na = evaluate("KMC-3Way-NoiseAware", g_na, e, e_s, ALPHA, tol, checked=c_na, lambda_check=lam, delta_star=ds)

                    # LLC-Cal (affected by noisy check on every triggered point)
                    L_val = _compute_llc(sc, X, X_ref, e_ref, sc.L_y)
                    g_l, c_l = gate_hybrid(np.ones(len(X), dtype=bool), L_val > tol, noisy_pass)
                    ev_l = evaluate("LLC-Cal", g_l, e, e_s, ALPHA, tol, checked=c_l, lambda_check=lam, delta_star=ds)

                    # RandomCheck at p=0.5
                    c_r = rng.random(len(X)) < 0.5
                    g_r = (~c_r) | noisy_pass
                    ev_r = evaluate("Random-50%", g_r, e, e_s, ALPHA, tol, checked=c_r, lambda_check=lam, delta_star=ds)

                    for pol, ev in [("KMC-3Way-Naive", ev_n), ("KMC-3Way-NoiseAware", ev_na),
                                    ("LLC-Cal", ev_l), ("Random-50%", ev_r)]:
                        rows.append(dict(exp="imperfect_check", param=eta, scenario=name, rep=rep, rho=rho,
                                         policy=pol, net=ev.delta, oracle=ds, check_rate=ev.check_rate))

    # D2: Calibration label noise (Gaussian sigma in {0.0, 0.05, 0.15, 0.30})
    for sig in [0.0, 0.05, 0.15, 0.30]:
        for name, sc, rhos in configs:
            for rep in range(n_reps):
                rng = np.random.default_rng(9500 + rep)
                X_ref = sc.sample_ref(800, rng)
                Y_ref_clean = sc.y(X_ref)
                Y_ref_noisy = Y_ref_clean + rng.normal(0.0, sig, size=Y_ref_clean.shape)
                e_ref_noisy = np.linalg.norm(sc.f(X_ref) - Y_ref_noisy, axis=1)
                tol = float(e_ref_noisy.mean()) + 0.1
                # Estimate sigma from noisy calibration data (for robust band!)
                sig_hat = estimate_noise_sigma_ref(X_ref, Y_ref_noisy, k=5) if sig > 0 else 0.0
                # Simultaneous high-prob noise inflation: ~2.5 * sig_hat
                sig_band = 2.5 * sig_hat
                for rho in rhos:
                    X = sc.sample_stream(rho, 0.0, 1000, rng)
                    Y, F, S = sc.y(X), sc.f(X), sc.s(X)
                    e, e_s = sc.e(X), sc.e_s(X)
                    ds = oracle_delta(e, e_s, ALPHA)
                    cp = e <= e_s

                    # Naive KMC-3Way (ignores label noise, sigma=0)
                    g0, c0, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref_noisy, sc.L_y, ALPHA, lam, cp, sigma=0.0)
                    ev0 = evaluate("KMC-3Way-NoSigma", g0, e, e_s, ALPHA, tol, checked=c0, lambda_check=lam, delta_star=ds)

                    # Noise-Aware KMC-3Way (uses data-estimated sigma_band)
                    gs, cs, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref_noisy, sc.L_y, ALPHA, lam, cp, sigma=sig_band)
                    evs = evaluate("KMC-3Way-SigmaBand", gs, e, e_s, ALPHA, tol, checked=cs, lambda_check=lam, delta_star=ds)

                    # LLC-Cal (using noisy e_ref)
                    L_val = _compute_llc(sc, X, X_ref, e_ref_noisy, sc.L_y)
                    gl, cl = gate_hybrid(np.ones(len(X), dtype=bool), L_val > tol, cp)
                    evl = evaluate("LLC-Cal", gl, e, e_s, ALPHA, tol, checked=cl, lambda_check=lam, delta_star=ds)

                    for pol, ev in [("KMC-3Way-NoSigma", ev0), ("KMC-3Way-SigmaBand", evs), ("LLC-Cal", evl)]:
                        rows.append(dict(exp="label_noise", param=sig, scenario=name, rep=rep, rho=rho,
                                         policy=pol, net=ev.delta, oracle=ds, check_rate=ev.check_rate))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "noise_imperfect.csv"), index=False)
    print("\n=== PART D: IMPERFECT CHECKS (eta) & LABEL NOISE (sigma) ===")
    for exp_name in ["imperfect_check", "label_noise"]:
        print(f"\n--- {exp_name} ---")
        piv = df[df.exp == exp_name].pivot_table(index=["scenario", "policy"], columns="param", values="net")
        print(piv.round(4).to_string())


if __name__ == "__main__":
    t_start = time.time()
    run_main_suite(n_reps=5)
    run_hierarchy_check(n_reps=5)
    run_ly_sensitivity(n_reps=5)
    run_noise_and_imperfect_checks(n_reps=5)
    print(f"\n[ALL SYNTHETIC PHASE 2 COMPLETE] total time = {time.time() - t_start:.1f}s")
