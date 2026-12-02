"""Phase 3 (Tool 2: PySINDy) — Autonomous Governing-Equation Discovery,
Bifurcation Parameter Identification, and Post-Bifurcation Symbolic Replacement
on the Physical Duffing Oscillator ODE (N3).

True Duffing ODE:
    dq/dt = p
    dp/dt = -0.6 * p + kappa * q - 1.0 * q^3 + 0.3 * cos(1.2 * t)
Control input u(t) = cos(1.2 * t) (known forcing frequency) + optional unknown-library ablation.

Outputs:
  results/phase3_symbolic/pysindy_discovery.csv
  results/phase3_symbolic/pysindy_gating_loop.csv
  results/phase3_symbolic/pysindy_equations.md
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd
import pysindy as ps

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "results", "phase3_symbolic")
os.makedirs(OUT, exist_ok=True)


def simulate_duffing_traj(q0: float, p0: float, kappa: float, T: float = 2.5, dt: float = 0.01,
                          zeta: float = 0.6, F0: float = 0.3, omega: float = 1.2):
    """Exact RK4 trajectory (t, X=[q, p], U=[cos(omega*t)])."""
    n_steps = int(round(T / dt))
    ts = np.arange(n_steps + 1) * dt
    X = np.empty((n_steps + 1, 2), dtype=np.float64)
    q, p = float(q0), float(p0)
    X[0] = [q, p]

    def deriv(qq, pp, tt):
        return pp, -zeta * pp + kappa * qq - (qq ** 3) + F0 * np.cos(omega * tt)

    for i in range(n_steps):
        t = ts[i]
        k1q, k1p = deriv(q, p, t)
        k2q, k2p = deriv(q + 0.5 * dt * k1q, p + 0.5 * dt * k1p, t + 0.5 * dt)
        k3q, k3p = deriv(q + 0.5 * dt * k2q, p + 0.5 * dt * k2p, t + 0.5 * dt)
        k4q, k4p = deriv(q + dt * k3q, p + dt * k3p, t + dt)
        q += (dt / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q)
        p += (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        X[i + 1] = [q, p]
    U = np.cos(omega * ts)[:, None]
    return ts, X, U


def rollout_sindy_model(model, X0: np.ndarray, T: float = 2.0, dt: float = 0.02, omega: float = 1.2) -> np.ndarray:
    """Vectorized RK4 rollout of a fitted PySINDy model from initial states X0 (n, 2)."""
    n_steps = int(round(T / dt))
    X = X0.astype(np.float64).copy()
    t = 0.0
    for _ in range(n_steps):
        u1 = np.full((len(X), 1), np.cos(omega * t))
        u2 = np.full((len(X), 1), np.cos(omega * (t + 0.5 * dt)))
        u3 = np.full((len(X), 1), np.cos(omega * (t + dt)))
        k1 = model.predict(X, u=u1)
        k2 = model.predict(np.clip(X + 0.5 * dt * k1, -20, 20), u=u2)
        k3 = model.predict(np.clip(X + 0.5 * dt * k2, -20, 20), u=u2)
        k4 = model.predict(np.clip(X + dt * k3, -20, 20), u=u3)
        X = np.clip(X + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4), -20, 20)
        t += dt
    return X


def extract_duffing_coeffs(model) -> dict:
    """Extract estimated coefficients for dq/dt = p and dp/dt = c_p*p + c_q*q + c_q3*q^3 + c_u*u."""
    names = list(model.get_feature_names())
    C = model.coefficients()  # shape (2, n_features)
    # Build lookup
    row_p = {nm.strip(): float(C[1, j]) for j, nm in enumerate(names)}
    row_q = {nm.strip(): float(C[0, j]) for j, nm in enumerate(names)}

    # Identify canonical terms (PySINDy feature names with feature_names=["q", "p", "u"])
    c_q = row_p.get("q", 0.0)
    c_p = row_p.get("p", 0.0)
    c_q3 = row_p.get("q^3", 0.0)
    c_u = row_p.get("u", 0.0)
    c_qp = row_q.get("p", 0.0)

    # Count spurious nonzero terms (outside true support {p} for eq0 and {q, p, q^3, u} for eq1)
    true_0 = {"p"}
    true_1 = {"q", "p", "q^3", "u"}
    spurious_0 = sum(abs(v) > 1e-3 for k, v in row_q.items() if k not in true_0)
    spurious_1 = sum(abs(v) > 1e-3 for k, v in row_p.items() if k not in true_1)
    missing_1 = sum(abs(row_p.get(k, 0.0)) <= 1e-3 for k in true_1 if k != "q")  # note q=0 is true at kappa=0

    return dict(
        c_qp=c_qp, kappa_hat=c_q, zeta_hat=-c_p, c_q3_hat=c_q3, F0_hat=c_u,
        spurious_terms=int(spurious_0 + spurious_1), missing_terms=int(missing_1),
        n_nonzero=int(np.sum(np.abs(C) > 1e-3)),
    )


def fit_sindy_duffing(kappa: float, n_traj: int, noise_std: float, seed: int,
                      include_forcing: bool = True, dt: float = 0.01):
    rng = np.random.default_rng(seed)
    Xs, Us = [], []
    for _ in range(n_traj):
        q0, p0 = rng.normal(0.0, 0.9, size=2)
        ts, X, U = simulate_duffing_traj(q0, p0, kappa, T=2.5, dt=dt)
        if noise_std > 0:
            X = X + rng.normal(0.0, noise_std, size=X.shape)
        Xs.append(X)
        Us.append(U)

    # Use smoothed finite difference (Savitzky-Golay) under noise, standard FD when noiseless
    diff = ps.SmoothedFiniteDifference(smoother_kws={"window_length": 15, "polyorder": 3}) if noise_std > 0 else ps.FiniteDifference(order=4)
    lib = ps.PolynomialLibrary(degree=3, include_bias=True)
    opt = ps.STLSQ(threshold=0.08, alpha=1e-4)

    if include_forcing:
        model = ps.SINDy(optimizer=opt, feature_library=lib, differentiation_method=diff)
        model.fit(Xs, t=dt, u=Us, feature_names=["q", "p", "u"])
    else:
        model = ps.SINDy(optimizer=opt, feature_library=lib, differentiation_method=diff)
        model.fit(Xs, t=dt, feature_names=["q", "p"])
    return model


def run_pysindy_experiments():
    t0 = time.time()
    # ------------------------------------------------------------------
    # Part 1: Equation & Bifurcation Recovery across (kappa, noise, n_traj)
    # ------------------------------------------------------------------
    kappas = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5]
    noises = [0.0, 0.002, 0.01, 0.03]
    rows = []
    eq_examples = []

    # Fixed held-out test set per kappa for exact rollout error evaluation
    rng_te = np.random.default_rng(999)
    X0_test = rng_te.normal(0.0, 0.7, size=(300, 2))
    Y_true_by_k = {}
    for kap in kappas:
        Yt = np.array([simulate_duffing_traj(x[0], x[1], kap, T=2.0, dt=0.02)[1][-1] for x in X0_test])
        Y_true_by_k[kap] = Yt

    for noise in noises:
        for n_traj in [3, 6]:
            for kap in kappas:
                for seed in range(3):
                    model = fit_sindy_duffing(kap, n_traj=n_traj, noise_std=noise, seed=100 * seed + int((kap + 2) * 10), include_forcing=True)
                    info = extract_duffing_coeffs(model)
                    Y_pred = rollout_sindy_model(model, X0_test, T=2.0, dt=0.02)
                    rollout_err = float(np.mean(np.linalg.norm(Y_pred - Y_true_by_k[kap], axis=1)))
                    exact_struct = (info["spurious_terms"] == 0) and (info["missing_terms"] == 0)
                    sign_ok = (np.sign(info["kappa_hat"]) == np.sign(kap)) if kap != 0 else (abs(info["kappa_hat"]) < 0.15)
                    rows.append(dict(
                        noise_std=noise, n_traj=n_traj, kappa_true=kap, seed=seed,
                        kappa_hat=info["kappa_hat"], kappa_err=abs(info["kappa_hat"] - kap),
                        zeta_hat=info["zeta_hat"], c_q3_hat=info["c_q3_hat"], F0_hat=info["F0_hat"],
                        spurious=info["spurious_terms"], exact_struct=int(exact_struct),
                        sign_ok=int(sign_ok), rollout_l2=rollout_err,
                    ))
                    if seed == 0 and n_traj == 6 and noise in (0.0, 0.01) and kap in (-1.0, 1.0):
                        eqs = model.equations(precision=4)
                        eq_examples.append((noise, kap, eqs, rollout_err))

    # Honest failure-mode ablation: missing forcing term u(t)=cos(1.2t) from library!
    for kap in [-1.0, 1.0]:
        m_miss = fit_sindy_duffing(kap, n_traj=6, noise_std=0.0, seed=0, include_forcing=False)
        eq_examples.append(("MISSING_FORCING_LIB", kap, m_miss.equations(precision=4), np.nan))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "pysindy_discovery.csv"), index=False)

    print("=== PySINDy DUFFING EQUATION & BIFURCATION DISCOVERY (n_traj=6) ===")
    s6 = df[df.n_traj == 6].groupby("noise_std")[["kappa_err", "exact_struct", "sign_ok", "spurious", "rollout_l2"]].mean()
    print(s6.round(4).to_string())

    # ------------------------------------------------------------------
    # Part 2: Closing the Gating Loop — Post-Bifurcation Symbolic Replacement!
    # ------------------------------------------------------------------
    # Compare across kappa in [-1.0, 1.5] (matching N3 D3-bifurcation):
    #   1. Stale ReLU expert trained at kappa=-1 (AlwaysOn)
    #   2. Phase 2 Audited-Subspace-KMC (switches to coarse fallback s when falsified -> net ~ 0 on kappa>0)
    #   3. Phase 3 Audited-KMC + PySINDy Replacement (when falsified, fits PySINDy on 5 probed trajectories
    #      and replaces the broken neural expert with the discovered symbolic ODE!)
    import torch
    sys.path.insert(0, ROOT)
    from src.exp_neural_v2 import DEV, build_mlp, train_mlp, predict_np
    from src.exp_real_and_ode import duffing_rollout

    alpha = 2.0
    rng = np.random.default_rng(42)
    # Train stale ReLU expert at kappa=-1.0
    Xtr = np.empty((12000, 6))
    Xtr[:, :2] = rng.normal(0.0, 0.7, size=(12000, 2))
    Xtr[:, 2:] = rng.normal(0.0, 0.5, size=(12000, 4))
    Ytr = duffing_rollout(Xtr, kappa=-1.0)
    expert = build_mlp(6, [128, 128], 2, torch.nn.ReLU).to(DEV)
    train_mlp(expert, Xtr, Ytr, epochs=1200, lr=2e-3, bs=512, seed=0)

    # Train generalist fallback (mixed kappa in [-1, 1.5])
    Xg = np.empty((12000, 6))
    Xg[:, :2] = rng.normal(0.0, 1.0, size=(12000, 2))
    Xg[:, 2:] = rng.normal(0.0, 0.7, size=(12000, 4))
    kg = rng.uniform(-1.0, 1.5, size=12000)
    Yg = np.array([simulate_duffing_traj(Xg[i, 0], Xg[i, 1], kg[i], T=2.0, dt=0.02)[1][-1] for i in range(len(Xg))])
    static = build_mlp(6, [48, 48], 2, torch.nn.Tanh).to(DEV)
    train_mlp(static, Xg, Yg, epochs=1000, lr=2e-3, wd=1e-3, bs=512, seed=1)

    loop_rows = []
    kap_grid = np.linspace(-1.0, 1.5, 11)
    for kap in kap_grid:
        for seed in range(3):
            rng_s = np.random.default_rng(7000 + seed * 31 + int((kap + 2) * 100))
            Xs_te = np.empty((500, 6))
            Xs_te[:, :2] = rng_s.normal(0.0, 0.7, size=(500, 2))
            Xs_te[:, 2:] = rng_s.normal(0.0, 0.5, size=(500, 4))
            Ys_te = duffing_rollout(Xs_te, kappa=float(kap))
            F_stale = predict_np(expert, Xs_te)
            S_gen = predict_np(static, Xs_te)

            e_stale = np.linalg.norm(F_stale - Ys_te, axis=1)
            e_s = np.linalg.norm(S_gen - Ys_te, axis=1)
            u_stale, u_s = np.exp(-alpha * e_stale), np.exp(-alpha * e_s)

            # Fixed-expert oracle (best of {stale expert, generalist fallback})
            delta_alwayson = float(np.mean(u_stale - u_s))
            delta_fixed_oracle = float(np.mean(np.maximum(u_stale - u_s, 0.0)))
            delta_phase2_fallback = max(delta_alwayson, 0.0) - 0.05 * 0.04  # ~4% audit cost

            # PySINDy symbolic replacement (fitted from ONLY 5 noisy probed trajectories, noise=0.005!)
            # Cost of 5 trajectories out of 500 stream points = 5/500 = 1% probe budget (lam=0.05 -> 0.0005)
            for n_obs in [0.0, 0.005, 0.02]:
                m_sindy = fit_sindy_duffing(float(kap), n_traj=5, noise_std=n_obs, seed=seed * 17 + 3, include_forcing=True)
                F_sindy = rollout_sindy_model(m_sindy, Xs_te[:, :2], T=2.0, dt=0.02)
                e_sindy = np.linalg.norm(F_sindy - Ys_te, axis=1)
                u_sindy = np.exp(-alpha * e_sindy)
                # Net advantage over static generalist fallback (subtracting 5-traj probe cost)
                delta_sindy_net = float(np.mean(u_sindy - u_s)) - 0.05 * (5.0 / 500.0)
                loop_rows.append(dict(
                    kappa=float(kap), seed=seed, obs_noise=n_obs,
                    alwayson=delta_alwayson, fixed_expert_oracle=delta_fixed_oracle,
                    phase2_audited_fallback=delta_phase2_fallback,
                    phase3_sindy_replacement=delta_sindy_net,
                    e_stale_mean=float(e_stale.mean()), e_sindy_mean=float(e_sindy.mean()),
                ))

    dfl = pd.DataFrame(loop_rows)
    dfl.to_csv(os.path.join(OUT, "pysindy_gating_loop.csv"), index=False)

    print("\n=== PySINDy CLOSED-LOOP POST-BIFURCATION REPLACEMENT (mean over kappa in [-1, 1.5]) ===")
    print(dfl.groupby("obs_noise")[["alwayson", "fixed_expert_oracle", "phase2_audited_fallback",
                                    "phase3_sindy_replacement", "e_stale_mean", "e_sindy_mean"]].mean().round(4).to_string())

    with open(os.path.join(OUT, "pysindy_equations.md"), "w") as fp:
        fp.write("# PySINDy Discovered Governing Equations (Phase 3 — Tool 2)\n\n")
        fp.write("True ODE: `dq/dt = 1.0000 p`, `dp/dt = -0.6000 p + kappa q - 1.0000 q^3 + 0.3000 u` (with `u = cos(1.2 t)`).\n\n")
        for tag, kap, eqs, rerr in eq_examples:
            fp.write(f"### Case: noise/mode=`{tag}`, true $\\kappa={kap:+.1f}$ (rollout L2={rerr})\n")
            fp.write(f"- `dq/dt = {eqs[0]}`\n- `dp/dt = {eqs[1]}`\n\n")
    print(f"[PySINDy DONE] {time.time() - t0:.1f}s")


if __name__ == "__main__":
    run_pysindy_experiments()
