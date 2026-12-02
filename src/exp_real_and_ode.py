"""Phase 2 Physical Dynamical System (Duffing ODE, d=6, m=2) and Real-World Benchmarks
(UCI Digits d=64 m=10, Clinical Diabetes d=10 m=1).

Outputs tidy CSVs to results/phase2_real/.
"""
from __future__ import annotations

import os, sys, time, zlib
import numpy as np
import pandas as pd
import torch
from sklearn.datasets import load_digits, load_diabetes
from sklearn.linear_model import Ridge

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gates import w1_nd, w1_cost, cost_local, cost_secant, gate_euclid, gate_sens, evaluate, oracle_delta
from src.kmc import (
    active_subspace_basis,
    estimate_lipschitz_ref,
    estimate_noise_sigma_ref,
    gate_kmc_3way,
    gate_sequential_audit,
    gate_audited_kmc_3way,
    gate_auto_audited_kmc,
    loo_kmc_check_rate,
    calibrate_ref_thresholds,
)
from src.exp_neural_v2 import build_mlp, train_mlp, predict_np, jacobian_np

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase2_real")
os.makedirs(OUT, exist_ok=True)


def _best_global(records: list[dict], pname: str, lam: float, group_cols=("scenario",)):
    df = pd.DataFrame(records)
    df["net"] = df["delta"] - lam * df["check_rate"]
    m = df.groupby([*group_cols, "param"])["net"].mean().reset_index()
    b = m.loc[m.groupby([*group_cols])["net"].idxmax(), [*group_cols, "param"]]
    out = df.merge(b, on=[*group_cols, "param"])
    out["policy"] = pname
    return out


# ===========================================================================
# N3: Physical Dynamical System — Double-Well Duffing Oscillator (d=6, m=2)
# ===========================================================================
def duffing_rollout(X: np.ndarray, kappa: float = -1.0, couple: float = 0.0,
                    T: float = 2.0, dt: float = 0.02, zeta: float = 0.6,
                    F0: float = 0.3, omega: float = 1.2) -> np.ndarray:
    """Vectorized RK4 integration of forced damped Duffing oscillator:
        dq/dt = p
        dp/dt = -zeta * p + kappa * q - q^3 + (F0 + couple * z1) * cos(omega * t)
    Input X: (n, 6) = [q0, p0, z1, z2, z3, z4]. Output: (n, 2) = [q(T), p(T)].
    At kappa < 0: single-well potential V(q) = -0.5*kappa*q^2 + 0.25*q^4 (smooth, unique attractor).
    At kappa > 0: double-well pitchfork bifurcation (two wells at q = +-sqrt(kappa), separatrix!).
    """
    q = X[:, 0].astype(np.float64).copy()
    p = X[:, 1].astype(np.float64).copy()
    z1 = X[:, 2].astype(np.float64)
    n_steps = int(round(T / dt))
    t = 0.0

    def deriv(qq, pp, tt):
        force = (F0 + couple * z1) * np.cos(omega * tt)
        # Clip extreme blowup only for numerical safety at very high energy
        dq = pp
        dp = -zeta * pp + kappa * qq - (qq ** 3) + force
        return dq, dp

    for _ in range(n_steps):
        k1q, k1p = deriv(q, p, t)
        k2q, k2p = deriv(q + 0.5 * dt * k1q, p + 0.5 * dt * k1p, t + 0.5 * dt)
        k3q, k3p = deriv(q + 0.5 * dt * k2q, p + 0.5 * dt * k2p, t + 0.5 * dt)
        k4q, k4p = deriv(q + dt * k3q, p + dt * k3p, t + dt)
        q += (dt / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q)
        p += (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
        t += dt

    return np.stack([q, p], axis=1)


def run_n3_duffing_ode(n_seeds: int = 3):
    t0 = time.time()
    d, m = 6, 2
    alpha, lam = 2.0, 0.05
    n_ref, n_stream = 600, 1000
    taus_grid = np.logspace(-2, 1.4, 30)

    rows_direct = []
    raw_euc, raw_sec, raw_loc = [], [], []

    for seed in range(n_seeds):
        rng = np.random.default_rng(3000 + seed)
        # Train expert MLP(6-128-128-2, ReLU) on single-well kappa=-1.0, (q0,p0) ~ N(0, 0.7^2), z ~ N(0, 0.5^2)
        def sample_ref_ode(n, r_):
            X = np.empty((n, d))
            X[:, :2] = r_.normal(0.0, 0.7, size=(n, 2))
            X[:, 2:] = r_.normal(0.0, 0.5, size=(n, 4))
            return X

        Xtr = sample_ref_ode(15000, rng)
        Ytr = duffing_rollout(Xtr, kappa=-1.0, couple=0.0)
        expert = build_mlp(d, [128, 128], m, torch.nn.ReLU).to(DEV)
        train_mlp(expert, Xtr, Ytr, epochs=1500, lr=2e-3, bs=512, seed=seed)
        mse_tr = float(np.mean((predict_np(expert, Xtr[:2000]) - Ytr[:2000]) ** 2))

        # Generalist fallback: Tanh MLP trained across broad kappa in [-1.0, 1.5], higher energy, and coupling
        Xg = np.empty((15000, d))
        Xg[:, :2] = rng.normal(0.0, 1.1, size=(15000, 2))
        Xg[:, 2:] = rng.normal(0.0, 0.8, size=(15000, 4))
        kg = rng.uniform(-1.0, 1.5, size=15000)
        # Vectorized rollout with per-sample kappa
        q, p = Xg[:, 0].copy(), Xg[:, 1].copy()
        dt = 0.02
        t = 0.0
        for _ in range(100):
            def dv(qq, pp, tt):
                return pp, -0.6 * pp + kg * qq - qq ** 3 + 0.3 * np.cos(1.2 * tt)
            k1q, k1p = dv(q, p, t)
            k2q, k2p = dv(q + 0.5 * dt * k1q, p + 0.5 * dt * k1p, t + 0.5 * dt)
            k3q, k3p = dv(q + 0.5 * dt * k2q, p + 0.5 * dt * k2p, t + 0.5 * dt)
            k4q, k4p = dv(q + dt * k3q, p + dt * k3p, t + dt)
            q += (dt / 6.0) * (k1q + 2 * k2q + 2 * k3q + k4q)
            p += (dt / 6.0) * (k1p + 2 * k2p + 2 * k3p + k4p)
            t += dt
        Yg = np.stack([q, p], axis=1)
        static = build_mlp(d, [48, 48], m, torch.nn.Tanh).to(DEV)
        train_mlp(static, Xg, Yg, epochs=1200, lr=2e-3, wd=1e-3, bs=512, seed=seed + 10)

        # Reference calibration data (D_ref ONLY!)
        X_ref = sample_ref_ode(n_ref, rng)
        Y_ref = duffing_rollout(X_ref, kappa=-1.0, couple=0.0)
        F_ref = predict_np(expert, X_ref)
        J_ref = jacobian_np(expert, X_ref, m)
        V_act, evals = active_subspace_basis(J_ref, rank=2)  # physics is 2-D!
        L_y_amb = estimate_lipschitz_ref(X_ref, Y_ref, mode="knn_quantile", q=0.99, k=15, inflate=1.15)
        L_y_sub = estimate_lipschitz_ref(X_ref @ V_act, Y_ref, mode="knn_quantile", q=0.99, k=15, inflate=1.15)

        # Misaligned generalist static_c that knows coupling z1 -> forcing
        Xc = sample_ref_ode(12000, rng); Xc[:, 2] += rng.uniform(0, 3.0, size=12000)
        Yc = duffing_rollout(Xc, kappa=-1.0, couple=0.8) + 0.25  # biased generalist
        static_c = build_mlp(d, [48, 48], m, torch.nn.Tanh).to(DEV)
        train_mlp(static_c, Xc, Yc, epochs=1200, lr=2e-3, wd=1e-3, bs=512, seed=seed + 20)

        # 4 physical shift scenarios
        scenarios = [
            ("D1-sensor-drift", "sensor", np.linspace(0, 4.0, 9), static),
            ("D2-high-energy", "energy", np.linspace(0, 1.2, 9), static),
            ("D3-bifurcation", "bifurc", np.linspace(-1.0, 1.5, 11), static),
            ("D4-coupling-leak", "couple", np.linspace(0, 3.5, 9), static_c),
        ]

        for scen, mode, rhos, st_mod in scenarios:
            S_ref_sc = predict_np(st_mod, X_ref)
            p_loo_sub = loo_kmc_check_rate(F_ref, S_ref_sc, X_ref, Y_ref, L_y_sub, alpha, lam, V=V_act, L_perp=0.0, seed=seed)
            for r_i, rho in enumerate(rhos):
                rng_s = np.random.default_rng(31000 * seed + 100 * r_i + zlib.crc32(scen.encode()) % 97)
                X = sample_ref_ode(n_stream, rng_s)
                kap, coup = -1.0, 0.0
                if mode == "sensor":
                    X[:, 2] += rho
                elif mode == "energy":
                    X[:, :2] *= (1.0 + rho)
                elif mode == "bifurc":
                    kap = float(rho)
                elif mode == "couple":
                    X[:, 2] += rho
                    coup = 0.8

                Y = duffing_rollout(X, kappa=kap, couple=coup)
                F = predict_np(expert, X)
                S = predict_np(st_mod, X)
                e = np.linalg.norm(F - Y, axis=1)
                e_s = np.linalg.norm(S - Y, axis=1)
                ds = oracle_delta(e, e_s, alpha)
                cp = e <= e_s

                # Distances (exact OT on 400 pts)
                w1 = w1_nd(X_ref[:400], X[:400])
                w1c_sec = w1_nd(F_ref[:400], F[:400])
                w1c_loc = w1_cost(cost_local(J_ref[:400], X_ref[:400], X[:400]))

                for tau in taus_grid:
                    re = evaluate("E", gate_euclid(w1, tau, n_stream), e, e_s, alpha, delta_star=ds)
                    raw_euc.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=re.delta, check_rate=0.0))
                    rs = evaluate("S", gate_sens(w1c_sec, tau, n_stream), e, e_s, alpha, delta_star=ds)
                    raw_sec.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=rs.delta, check_rate=0.0))
                    rl = evaluate("L", gate_sens(w1c_loc, tau, n_stream), e, e_s, alpha, delta_star=ds)
                    raw_loc.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=rl.delta, check_rate=0.0))

                def rec(pname, gp, chkp=None, extra=None):
                    ev = evaluate(pname, gp, e, e_s, alpha, checked=chkp, lambda_check=lam, delta_star=ds)
                    row = dict(scenario=scen, seed=seed, rho=rho, policy=pname,
                               net=ev.delta, check_rate=ev.check_rate, gap=ev.gap, oracle=ds,
                               w1=w1, w1c_sec=w1c_sec, w1c_loc=w1c_loc)
                    if extra:
                        row.update(extra)
                    rows_direct.append(row)

                rec("Oracle", cp)
                rec("AlwaysOn", np.ones(n_stream, dtype=bool))
                g_amb, c_amb, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_amb, alpha, lam, cp)
                rec("Ambient-KMC-3Way", g_amb, c_amb)
                g_sub, c_sub, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_sub, alpha, lam, cp, V=V_act, L_perp=0.0)
                rec("Subspace-KMC-3Way", g_sub, c_sub)
                g_sq, c_sq, _ = gate_sequential_audit(e, e_s, alpha, lam, check_pass=cp, seed=seed * 50 + r_i)
                rec("SeqAudit", g_sq, c_sq)
                g_as, c_as, i_as = gate_audited_kmc_3way(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=20, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.10, tol_slack=0.08, reanchor=True, seed=seed * 50 + r_i,
                )
                rec("Audited-Subspace-KMC", g_as, c_as, extra=dict(falsified=int(i_as["falsified"])))
                g_au, c_au, i_au = gate_auto_audited_kmc(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, F_ref, S_ref_sc, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=20, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.10, tol_slack=0.08, seed=seed * 50 + r_i, loo_rate_cached=p_loo_sub,
                )
                rec("Auto-Audited-KMC", g_au, c_au, extra=dict(falsified=int(i_au["falsified"]), p_loo=p_loo_sub))

        print(f"[N3 Duffing ODE] seed={seed} done (mse={mse_tr:.2e}, evals={np.round(evals, 3)}) t={time.time()-t0:.1f}s", flush=True)

    df_all = pd.concat([
        pd.DataFrame(rows_direct),
        _best_global(raw_euc, "Euclid-OracleTuned", lam),
        _best_global(raw_sec, "Sens-sec-OracleTuned", lam),
        _best_global(raw_loc, "Sens-loc-OracleTuned", lam),
    ], ignore_index=True)
    df_all.to_csv(os.path.join(OUT, "n3_duffing_streams.csv"), index=False)

    summ = df_all.groupby(["scenario", "policy", "seed"]).agg(
        net=("net", "mean"), check_rate=("check_rate", "mean"), falsified=("falsified", "mean")
    ).reset_index().groupby(["scenario", "policy"]).agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("check_rate", "mean"), fals_rate=("falsified", "mean")
    ).reset_index()
    gcs = []
    for _, r in summ.iterrows():
        sub = summ[summ.scenario == r.scenario]
        orc = sub.loc[sub.policy == "Oracle", "net_mean"].iloc[0]
        euc = sub.loc[sub.policy == "Euclid-OracleTuned", "net_mean"].iloc[0]
        gcs.append((r.net_mean - euc) / (orc - euc) if (orc - euc) > 1e-9 else np.nan)
    summ["gc_vs_euclid_ot"] = gcs
    summ.to_csv(os.path.join(OUT, "n3_duffing_summary.csv"), index=False)
    print("\n=== N3 DUFFING ODE (d=6, m=2) SUMMARY ===")
    for sc, g in summ.groupby("scenario"):
        print(f"\n--- {sc} ---")
        print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ===========================================================================
# N4a: Real-World 64-D Vision Benchmark — UCI Digits (d=64, m=10)
# ===========================================================================
def run_n4a_digits(n_seeds: int = 5):
    t0 = time.time()
    data = load_digits()
    X_all = (data.data / 16.0).astype(np.float64)  # (1797, 64) in [0, 1]
    y_all = data.target.astype(int)
    Y_onehot = np.eye(10, dtype=np.float64)[y_all]

    # Identify border pixels of 8x8 grid (nearly unused by digits -> natural nullspace!)
    border_mask = np.zeros((8, 8), dtype=bool)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = True
    border_idx = np.where(border_mask.ravel())[0]  # 28 border pixels

    alpha, lam = 2.0, 0.05
    taus_grid = np.logspace(-2, 1.5, 30)
    rows_direct = []
    raw_euc, raw_sec = [], []

    for seed in range(n_seeds):
        rng = np.random.default_rng(4000 + seed)
        perm = rng.permutation(len(X_all))
        tr_idx, ref_idx, te_idx = perm[:900], perm[900:1250], perm[1250:]
        Xtr, ytr, Ytr = X_all[tr_idx], y_all[tr_idx], Y_onehot[tr_idx]
        X_ref, y_ref, Y_ref = X_all[ref_idx], y_all[ref_idx], Y_onehot[ref_idx]
        X_te, y_te, Y_te = X_all[te_idx], y_all[te_idx], Y_onehot[te_idx]

        # Expert: Specialist ReLU MLP trained on clean digits (cross-entropy -> softmax probs)
        expert = build_mlp(64, [128, 64], 10, torch.nn.ReLU).to(DEV)
        torch.manual_seed(seed)
        opt = torch.optim.Adam(expert.parameters(), lr=3e-3, weight_decay=1e-4)
        Xt_t = torch.tensor(Xtr, dtype=torch.float32, device=DEV)
        yt_t = torch.tensor(ytr, dtype=torch.long, device=DEV)
        expert.train()
        for _ in range(350):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(expert(Xt_t), yt_t)
            loss.backward(); opt.step()
        expert.eval()

        # Generalist fallback: heavily augmented (noise + rotations + label smoothing) MLP
        # Lower peak confidence on clean digits, much better under corruption/rotation!
        X_aug_list, y_aug_list = [Xtr], [ytr]
        for k_rot in [1, 2, 3]:
            Xr_rot = np.rot90(Xtr.reshape(-1, 8, 8), k=k_rot, axes=(1, 2)).reshape(-1, 64)
            X_aug_list.append(Xr_rot); y_aug_list.append(ytr)
        for sig_a in [0.25, 0.45]:
            X_aug_list.append(np.clip(Xtr + rng.normal(0, sig_a, Xtr.shape), 0, 1)); y_aug_list.append(ytr)
        X_aug = np.vstack(X_aug_list); y_aug = np.concatenate(y_aug_list)
        static = build_mlp(64, [96, 64], 10, torch.nn.Tanh).to(DEV)
        torch.manual_seed(seed + 100)
        opt_s = torch.optim.Adam(static.parameters(), lr=3e-3, weight_decay=5e-3)
        Xa_t = torch.tensor(X_aug, dtype=torch.float32, device=DEV)
        ya_t = torch.tensor(y_aug, dtype=torch.long, device=DEV)
        static.train()
        for _ in range(300):
            idx_b = torch.randint(0, len(Xa_t), (512,), device=DEV)
            opt_s.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(static(Xa_t[idx_b]), ya_t[idx_b], label_smoothing=0.25)
            loss.backward(); opt_s.step()
        static.eval()

        @torch.no_grad()
        def probs(mod, X_):
            logits = mod(torch.tensor(X_, dtype=torch.float32, device=DEV))
            return torch.softmax(logits, dim=1).cpu().numpy().astype(np.float64)

        def prob_jac(mod, X_):
            Xt = torch.tensor(X_, dtype=torch.float32, device=DEV).detach().clone().requires_grad_(True)
            p = torch.softmax(mod(Xt), dim=1)
            J = np.empty((len(X_), 10, 64), dtype=np.float64)
            for j in range(10):
                g, = torch.autograd.grad(p[:, j].sum(), Xt, retain_graph=(j < 9))
                J[:, j, :] = g.detach().cpu().numpy()
            return J

        F_ref = probs(expert, X_ref)
        S_ref = probs(static, X_ref)
        J_ref = prob_jac(expert, X_ref)
        V_act, _ = active_subspace_basis(J_ref, rank=12)
        # Empirical Lipschitz estimate on real discrete-label data (finite approximation!)
        L_y_sub = estimate_lipschitz_ref(X_ref @ V_act, Y_ref, mode="knn_quantile", q=0.90, k=10, inflate=1.0)
        L_y_amb = estimate_lipschitz_ref(X_ref, Y_ref, mode="knn_quantile", q=0.90, k=10, inflate=1.0)
        p_loo_dig = loo_kmc_check_rate(F_ref, S_ref, X_ref, Y_ref, L_y_sub, alpha, lam, V=V_act, L_perp=0.0, seed=seed)

        acc_exp = float(np.mean(F_ref.argmax(1) == y_ref))
        acc_sta = float(np.mean(probs(static, X_ref).argmax(1) == y_ref))

        # 4 real-world distribution shift sweeps
        shifts = [
            ("R1-border-drift", "border", np.linspace(0.0, 0.8, 7)),
            ("R2-noise-corrupt", "noise", np.linspace(0.0, 0.55, 7)),
            ("R3-rot90-mix", "rot", np.linspace(0.0, 1.0, 7)),
            ("R4-label-flip", "flip", np.linspace(0.0, 0.8, 7)),
        ]
        n_s = len(X_te)  # 547 real test images per stream!
        for scen, mode, rhos in shifts:
            for r_i, rho in enumerate(rhos):
                rng_s = np.random.default_rng(41000 * seed + 97 * r_i + zlib.crc32(scen.encode()) % 89)
                X = X_te.copy()
                y_cur = y_te.copy()
                if mode == "border":
                    # Add uniform brightness shift strictly to corner/outermost low-usage pixels
                    X[:, border_idx] = np.clip(X[:, border_idx] + rho, 0.0, 1.0)
                elif mode == "noise":
                    X = np.clip(X + rng_s.normal(0.0, rho, X.shape), 0.0, 1.0)
                elif mode == "rot":
                    mask = rng_s.random(n_s) < rho
                    if np.any(mask):
                        X[mask] = np.rot90(X[mask].reshape(-1, 8, 8), k=1, axes=(1, 2)).reshape(-1, 64)
                elif mode == "flip":
                    # Target-side concept drift: fraction rho of labels shift cyclically (y -> (y+1)%10)
                    mask = rng_s.random(n_s) < rho
                    y_cur[mask] = (y_cur[mask] + 1) % 10

                Y = np.eye(10, dtype=np.float64)[y_cur]
                F = probs(expert, X)
                S = probs(static, X)
                e = np.linalg.norm(F - Y, axis=1)
                e_s = np.linalg.norm(S - Y, axis=1)
                ds = oracle_delta(e, e_s, alpha)
                cp = e <= e_s

                w1 = w1_nd(X_ref, X[:len(X_ref)])
                w1c = w1_nd(F_ref, F[:len(X_ref)])

                for tau in taus_grid:
                    re = evaluate("E", gate_euclid(w1, tau, n_s), e, e_s, alpha, delta_star=ds)
                    raw_euc.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=re.delta, check_rate=0.0))
                    rs = evaluate("S", gate_sens(w1c, tau, n_s), e, e_s, alpha, delta_star=ds)
                    raw_sec.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=rs.delta, check_rate=0.0))

                def rec(pname, gp, chkp=None, extra=None):
                    ev = evaluate(pname, gp, e, e_s, alpha, checked=chkp, lambda_check=lam, delta_star=ds)
                    row = dict(scenario=scen, seed=seed, rho=rho, policy=pname,
                               net=ev.delta, check_rate=ev.check_rate, gap=ev.gap, oracle=ds,
                               w1=w1, w1c=w1c)
                    if extra:
                        row.update(extra)
                    rows_direct.append(row)

                rec("Oracle", cp)
                rec("AlwaysOn", np.ones(n_s, dtype=bool))
                g_sq, c_sq, _ = gate_sequential_audit(e, e_s, alpha, lam, check_pass=cp, m_max=120, seed=seed * 50 + r_i)
                rec("SeqAudit", g_sq, c_sq)
                g_sub, c_sub, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_sub, alpha, lam, cp, V=V_act, L_perp=0.0)
                rec("Subspace-KMC-3Way", g_sub, c_sub)
                g_as, c_as, i_as = gate_audited_kmc_3way(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=20, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.15, tol_slack=0.15, m_max_audit=120, reanchor=True, seed=seed * 50 + r_i,
                )
                rec("Audited-Subspace-KMC", g_as, c_as, extra=dict(falsified=int(i_as["falsified"])))
                g_au, c_au, i_au = gate_auto_audited_kmc(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, F_ref, S_ref, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=20, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.15, tol_slack=0.15, m_max_audit=120, seed=seed * 50 + r_i,
                    loo_rate_cached=p_loo_dig,
                )
                rec("Auto-Audited-KMC", g_au, c_au, extra=dict(falsified=int(i_au["falsified"]), p_loo=p_loo_dig))

        print(f"[N4a Digits] seed={seed} done (acc_exp={acc_exp:.3f}, acc_sta={acc_sta:.3f}) t={time.time()-t0:.1f}s", flush=True)

    df_all = pd.concat([
        pd.DataFrame(rows_direct),
        _best_global(raw_euc, "Euclid-OracleTuned", lam),
        _best_global(raw_sec, "Sens-sec-OracleTuned", lam),
    ], ignore_index=True)
    df_all.to_csv(os.path.join(OUT, "n4a_digits_streams.csv"), index=False)
    summ = df_all.groupby(["scenario", "policy", "seed"]).agg(
        net=("net", "mean"), check_rate=("check_rate", "mean"), falsified=("falsified", "mean")
    ).reset_index().groupby(["scenario", "policy"]).agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("check_rate", "mean"), fals_rate=("falsified", "mean")
    ).reset_index()
    gcs = []
    for _, r in summ.iterrows():
        sub = summ[summ.scenario == r.scenario]
        orc = sub.loc[sub.policy == "Oracle", "net_mean"].iloc[0]
        euc = sub.loc[sub.policy == "Euclid-OracleTuned", "net_mean"].iloc[0]
        gcs.append((r.net_mean - euc) / (orc - euc) if (orc - euc) > 1e-9 else np.nan)
    summ["gc_vs_euclid_ot"] = gcs
    summ.to_csv(os.path.join(OUT, "n4a_digits_summary.csv"), index=False)
    print("\n=== N4a UCI DIGITS (d=64, m=10) SUMMARY ===")
    for sc, g in summ.groupby("scenario"):
        print(f"\n--- {sc} ---")
        print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


# ===========================================================================
# N4b: Real-World Noisy Clinical Regression — Diabetes (d=10, m=1)
# ===========================================================================
def run_n4b_diabetes(n_seeds: int = 10):
    t0 = time.time()
    data = load_diabetes()
    X_raw = data.data.astype(np.float64)
    y_raw = data.target.astype(np.float64)

    # Feature index 2 is BMI (strongest predictor in Diabetes dataset)
    bmi_raw = X_raw[:, 2]
    alpha, lam = 1.5, 0.05
    taus_grid = np.logspace(-2, 1.5, 30)

    rows_direct = []
    raw_euc, raw_sec = [], []

    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed)
        # Strict 3-way disjoint split of low-BMI patients (tr / ref / te_low) — ZERO leakage!
        # (Fixes Phase 2 BUG-01 where X_ref was resampled into test streams and scaling used full data.)
        low_mask = bmi_raw <= np.quantile(bmi_raw, 0.65)
        high_mask = ~low_mask
        low_idx = rng.permutation(np.where(low_mask)[0])
        high_idx = np.where(high_mask)[0]

        tr_idx = low_idx[:150]
        ref_idx = low_idx[150:220]      # 70 disjoint calibration patients
        te_low_idx = low_idx[220:]      # ~67 strictly held-out in-distribution test patients!

        # Standardize strictly from training split ONLY (zero test-set statistics leaked!)
        x_mu, x_sd = X_raw[tr_idx].mean(0), np.maximum(X_raw[tr_idx].std(0), 1e-8)
        y_mu, y_sd = float(y_raw[tr_idx].mean()), max(float(y_raw[tr_idx].std()), 1e-8)
        X_all = (X_raw - x_mu) / x_sd
        y_all = ((y_raw - y_mu) / y_sd)[:, None]

        Xtr, Ytr = X_all[tr_idx], y_all[tr_idx]
        X_ref, Y_ref = X_all[ref_idx], y_all[ref_idx]
        X_low_test, Y_low_test = X_all[te_low_idx], y_all[te_low_idx]

        # Specialist expert: ReLU MLP overfit/specialized to lower-BMI subpopulation
        expert = build_mlp(10, [64, 64], 1, torch.nn.ReLU).to(DEV)
        train_mlp(expert, Xtr, Ytr, epochs=800, lr=3e-3, wd=1e-4, bs=64, seed=seed)

        # Conservative generalist fallback: Ridge trained on a held-out broad sample
        broad_idx = np.concatenate([tr_idx, rng.choice(high_idx, size=len(high_idx) // 3, replace=False)])
        eval_high_idx = np.setdiff1d(high_idx, broad_idx)
        ridge = Ridge(alpha=25.0).fit(X_all[broad_idx], y_all[broad_idx].ravel())

        def pred_s(X_):
            return ridge.predict(X_)[:, None]

        F_ref = predict_np(expert, X_ref)
        S_ref = pred_s(X_ref)
        J_ref = jacobian_np(expert, X_ref, 1)
        V_act, _ = active_subspace_basis(J_ref, rank=4)
        # Estimate BOTH L_y and irreducible clinical noise sigma strictly from D_ref!
        sig_hat = estimate_noise_sigma_ref(X_ref, Y_ref, k=7)
        L_y_sub = estimate_lipschitz_ref(X_ref @ V_act, Y_ref, mode="knn_quantile", q=0.75, k=10, inflate=1.0)
        L_y_amb = estimate_lipschitz_ref(X_ref, Y_ref, mode="knn_quantile", q=0.75, k=10, inflate=1.0)
        p_loo_diab = loo_kmc_check_rate(F_ref, S_ref, X_ref, Y_ref, L_y_sub, alpha, lam,
                                        sigma=1.5 * sig_hat, V=V_act, L_perp=0.0, seed=seed)

        # Build 2 real-world shift sweeps using strictly DISJOINT held-out test patients!
        X_high_test = X_all[eval_high_idx]
        Y_high_test = y_all[eval_high_idx]

        for scen, mode, rhos in [
            ("C1-BMI-subpop-shift", "bmi", np.linspace(0.0, 1.0, 7)),
            ("C2-assay-target-shift", "assay", np.linspace(0.0, 1.8, 7)),
        ]:
            for r_i, rho in enumerate(rhos):
                rng_s = np.random.default_rng(51000 * seed + 71 * r_i + zlib.crc32(scen.encode()) % 73)
                n_s = 150
                if mode == "bmi":
                    k_hi = int(round(rho * n_s))
                    k_lo = n_s - k_hi
                    i_lo = rng_s.choice(len(X_low_test), k_lo, replace=True)
                    i_hi = rng_s.choice(len(X_high_test), k_hi, replace=True)
                    X = np.vstack([X_low_test[i_lo], X_high_test[i_hi]])
                    Y = np.vstack([Y_low_test[i_lo], Y_high_test[i_hi]])
                else:
                    i_lo = rng_s.choice(len(X_low_test), n_s, replace=True)
                    X = X_low_test[i_lo].copy()
                    Y = Y_low_test[i_lo] + rho  # target shift on strictly held-out patients!

                F = predict_np(expert, X)
                S = pred_s(X) + (0.0 if mode == "bmi" else rho * 0.7)  # generalist partially recalibrated
                e = np.linalg.norm(F - Y, axis=1)
                e_s = np.linalg.norm(S - Y, axis=1)
                ds = oracle_delta(e, e_s, alpha)
                cp = e <= e_s

                w1 = w1_nd(X_ref, X)
                w1c = w1_nd(F_ref, F)
                for tau in taus_grid:
                    re = evaluate("E", gate_euclid(w1, tau, n_s), e, e_s, alpha, delta_star=ds)
                    raw_euc.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=re.delta, check_rate=0.0))
                    rs = evaluate("S", gate_sens(w1c, tau, n_s), e, e_s, alpha, delta_star=ds)
                    raw_sec.append(dict(scenario=scen, seed=seed, rho=rho, param=tau, delta=rs.delta, check_rate=0.0))

                def rec(pname, gp, chkp=None, extra=None):
                    ev = evaluate(pname, gp, e, e_s, alpha, checked=chkp, lambda_check=lam, delta_star=ds)
                    row = dict(scenario=scen, seed=seed, rho=rho, policy=pname,
                               net=ev.delta, check_rate=ev.check_rate, gap=ev.gap, oracle=ds,
                               sig_hat=sig_hat)
                    if extra:
                        row.update(extra)
                    rows_direct.append(row)

                rec("Oracle", cp)
                rec("AlwaysOn", np.ones(n_s, dtype=bool))
                g_sq, c_sq, _ = gate_sequential_audit(e, e_s, alpha, lam, check_pass=cp, m_max=60, seed=seed * 30 + r_i)
                rec("SeqAudit", g_sq, c_sq)
                g_k, c_k, _, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref, L_y_sub, alpha, lam, cp,
                                                  sigma=1.5 * sig_hat, V=V_act, L_perp=0.0)
                rec("Subspace-KMC-3Way", g_k, c_k)
                g_a, c_a, i_a = gate_audited_kmc_3way(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=16, sigma=1.5 * sig_hat, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.25, tol_slack=0.1, m_max_audit=60, reanchor=True, seed=seed * 30 + r_i,
                )
                rec("Audited-Subspace-KMC", g_a, c_a, extra=dict(falsified=int(i_a["falsified"])))
                g_au, c_au, i_au = gate_auto_audited_kmc(
                    F, S, X, Y, e, e_s, X_ref, Y_ref, F_ref, S_ref, L_y_sub, alpha, lam,
                    check_pass=cp, m_probe=16, sigma=1.5 * sig_hat, V=V_act, L_perp=0.0,
                    viol_frac_thresh=0.25, tol_slack=0.1, m_max_audit=60, seed=seed * 30 + r_i,
                    loo_rate_cached=p_loo_diab,
                )
                rec("Auto-Audited-KMC", g_au, c_au, extra=dict(falsified=int(i_au["falsified"]), p_loo=p_loo_diab))

    df_all = pd.concat([
        pd.DataFrame(rows_direct),
        _best_global(raw_euc, "Euclid-OracleTuned", lam),
        _best_global(raw_sec, "Sens-sec-OracleTuned", lam),
    ], ignore_index=True)
    df_all.to_csv(os.path.join(OUT, "n4b_diabetes_streams.csv"), index=False)
    summ = df_all.groupby(["scenario", "policy", "seed"]).agg(
        net=("net", "mean"), check_rate=("check_rate", "mean"), falsified=("falsified", "mean")
    ).reset_index().groupby(["scenario", "policy"]).agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("check_rate", "mean"), fals_rate=("falsified", "mean")
    ).reset_index()
    gcs = []
    for _, r in summ.iterrows():
        sub = summ[summ.scenario == r.scenario]
        orc = sub.loc[sub.policy == "Oracle", "net_mean"].iloc[0]
        euc = sub.loc[sub.policy == "Euclid-OracleTuned", "net_mean"].iloc[0]
        gcs.append((r.net_mean - euc) / (orc - euc) if (orc - euc) > 1e-9 else np.nan)
    summ["gc_vs_euclid_ot"] = gcs
    summ.to_csv(os.path.join(OUT, "n4b_diabetes_summary.csv"), index=False)
    print(f"\n=== N4b CLINICAL DIABETES (d=10, m=1, noisy!) SUMMARY ({time.time()-t0:.1f}s) ===")
    for sc, g in summ.groupby("scenario"):
        print(f"\n--- {sc} ---")
        print(g.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    t_start = time.time()
    run_n3_duffing_ode(n_seeds=3)
    run_n4a_digits(n_seeds=5)
    run_n4b_diabetes(n_seeds=10)
    print(f"\n[ALL REAL & ODE EXPERIMENTS COMPLETE] total time = {time.time() - t_start:.1f}s")
