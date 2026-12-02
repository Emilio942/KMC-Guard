"""Phase 2 Neural GPU Experiments (RTX 3060):
  N2a: Empirical test of Theorem 7 (Tangent-Plane Collapse of Local Sensitivity OT)
       across activations {ReLU, Tanh, GELU, SiLU} and output dims m in {1, 2, 4, 8, 16} (d=16).
  N2b: High-dimensional scaling (d in {4, 8, 16, 32, 64}, fixed core rank r=4)
       comparing Euclid, Sens-sec, Ambient-LLC, Ambient-KMC-3Way, Active-Subspace-KMC-3Way,
       SeqAudit, and Audited-Subspace-KMC across S1-S4 (aligned, misaligned, extrapolation, pitchfork).

Outputs tidy CSVs to results/phase2_neural/.
"""
from __future__ import annotations

import os, sys, time, zlib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gates import w1_nd, w1_cost, cost_local, cost_secant, gate_euclid, gate_sens, gate_hybrid, evaluate, oracle_delta
from src.kmc import (
    active_subspace_basis,
    estimate_lipschitz_ref,
    gate_kmc_3way,
    gate_sequential_audit,
    gate_audited_kmc_3way,
)

DEV = "cuda" if torch.cuda.is_available() else "cpu"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "phase2_neural")
os.makedirs(OUT, exist_ok=True)
torch.set_default_dtype(torch.float32)  # fast GPU training; distances computed in float64


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def make_A(d: int, r: int, rng: np.random.Generator) -> np.ndarray:
    Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return Q[:, :r].T.copy()  # (r, d)


def build_mlp(d_in: int, hidden: list[int], d_out: int, act_cls) -> torch.nn.Module:
    layers, last = [], d_in
    for h in hidden:
        layers += [torch.nn.Linear(last, h), act_cls()]
        last = h
    layers += [torch.nn.Linear(last, d_out)]
    return torch.nn.Sequential(*layers)


def train_mlp(model: torch.nn.Module, X: np.ndarray, Y: np.ndarray,
              epochs: int = 1200, lr: float = 2e-3, wd: float = 0.0, bs: int = 512, seed: int = 0):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    Yt = torch.tensor(Y, dtype=torch.float32, device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = torch.Generator(device=DEV).manual_seed(seed)
    n = len(Xt)
    model.train()
    for _ in range(epochs):
        idx = torch.randint(0, n, (bs,), generator=g, device=DEV)
        opt.zero_grad(set_to_none=True)
        loss = ((model(Xt[idx]) - Yt[idx]) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def predict_np(model: torch.nn.Module, X: np.ndarray) -> np.ndarray:
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    outs = [model(Xt[i:i + 4096]).cpu().numpy() for i in range(0, len(Xt), 4096)]
    return np.vstack(outs).astype(np.float64)


def jacobian_np(model: torch.nn.Module, X: np.ndarray, m_out: int) -> np.ndarray:
    """Compute exact Jacobian (n, m_out, d) via batched reverse-mode AD."""
    Xt = torch.tensor(X, dtype=torch.float32, device=DEV)
    n, d = Xt.shape
    J = np.empty((n, m_out, d), dtype=np.float64)
    for start in range(0, n, 512):
        xb = Xt[start:start + 512].detach().clone().requires_grad_(True)
        yb = model(xb)
        for j in range(m_out):
            g, = torch.autograd.grad(yb[:, j].sum(), xb, retain_graph=(j < m_out - 1))
            J[start:start + len(xb), j, :] = g.detach().cpu().numpy()
    return J


def grad_norm_path_sup_1d_out(model: torch.nn.Module, a: np.ndarray, b: np.ndarray, n_grid: int = 24) -> np.ndarray:
    """sup ||grad f|| along segments a -> b for scalar-output model."""
    at = torch.tensor(a, dtype=torch.float32, device=DEV)
    bt = torch.tensor(b, dtype=torch.float32, device=DEV)
    t = torch.linspace(0.0, 1.0, n_grid, device=DEV)[None, :, None]
    seg = (at[:, None, :] + t * (bt - at)[:, None, :]).reshape(-1, a.shape[1])
    norms = []
    for i in range(0, len(seg), 4096):
        xb = seg[i:i + 4096].detach().clone().requires_grad_(True)
        out = model(xb).sum()
        g, = torch.autograd.grad(out, xb)
        norms.append(g.norm(dim=1).detach())
    vals = torch.cat(norms).reshape(len(a), n_grid)
    return vals.max(dim=1).values.cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------------
# N2a: Theorem 7 Empirical Verification (Tangent-Plane Collapse across act & m)
# ---------------------------------------------------------------------------
def run_n2a_tangent_collapse(n_seeds: int = 3):
    t0 = time.time()
    d = 16
    sigma = 1.6
    n_ot = 400
    acts = [
        ("ReLU", torch.nn.ReLU),
        ("Tanh", torch.nn.Tanh),
        ("GELU", torch.nn.GELU),
        ("SiLU", torch.nn.SiLU),
    ]
    m_list = [1, 2, 4, 8, 16]
    rows = []

    for m in m_list:
        for act_name, act_cls in acts:
            for seed in range(n_seeds):
                rng = np.random.default_rng(1000 * m + 100 * seed + zlib.crc32(act_name.encode()) % 97)
                A = make_A(d, m, rng)

                def y_fn(X):
                    U = X @ A.T  # (n, m)
                    # Smooth nonlinear vector target with curvature in every output dim
                    U_shift = np.roll(U, -1, axis=1) if m > 1 else U
                    return np.sin(U) + 0.4 * np.cos(U_shift) + 0.25 * (U ** 2)

                Xtr = rng.standard_normal((12000, d))
                Ytr = y_fn(Xtr)
                model = build_mlp(d, [128, 128], m, act_cls).to(DEV)
                train_mlp(model, Xtr, Ytr, epochs=1000, lr=2e-3, bs=512, seed=seed)
                tr_mse = float(np.mean((predict_np(model, Xtr[:2000]) - Ytr[:2000]) ** 2))

                Xa = rng.standard_normal((n_ot, d))
                Xb = sigma * rng.standard_normal((n_ot, d))
                Fa, Fb = predict_np(model, Xa), predict_np(model, Xb)
                Ja = jacobian_np(model, Xa, m)
                Jb = jacobian_np(model, Xb, m)

                C_sec = cost_secant(Fa, Fb)
                C_fwd = cost_local(Ja, Xa, Xb)
                C_rev = cost_local(Jb, Xb, Xa)  # reverse direction!

                w_sec = w1_cost(C_sec)
                w_fwd = w1_cost(C_fwd)
                w_rev = w1_cost(C_rev)
                w_euc = w1_nd(Xa, Xb)
                corr_fwd = float(np.corrcoef(C_fwd.ravel(), C_sec.ravel())[0, 1])
                corr_rev = float(np.corrcoef(C_rev.T.ravel(), C_sec.ravel())[0, 1])
                med_ratio = float(np.median(C_fwd.ravel() / np.maximum(C_sec.ravel(), 1e-12)))

                # Also check effective Jacobian rank on Xa
                M = np.einsum("nmi,nmj->ij", Ja, Ja) / len(Ja)
                evals = np.linalg.eigvalsh(M)
                null_dim = int(d - m)

                rows.append(dict(
                    d=d, m=m, null_dim=null_dim, act=act_name, seed=seed,
                    train_mse=tr_mse, w_euclid=w_euc, w_sec=w_sec,
                    w_loc_fwd=w_fwd, w_loc_rev=w_rev,
                    collapse_ratio_fwd=w_fwd / max(w_sec, 1e-12),
                    collapse_ratio_rev=w_rev / max(w_sec, 1e-12),
                    asym_rev_over_fwd=w_rev / max(w_fwd, 1e-12),
                    corr_fwd_sec=corr_fwd, corr_rev_sec=corr_rev,
                    pointwise_med_ratio=med_ratio,
                ))
        print(f"[N2a] m={m:2d} done ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "n2a_tangent_collapse.csv"), index=False)
    print("\n=== N2a: TANGENT-PLANE COLLAPSE (W_loc_fwd / W_sec) ===")
    piv = df.pivot_table(index="m", columns="act", values="collapse_ratio_fwd")
    print(piv.round(4).to_string())
    print("\n=== N2a: ASYMMETRY RATIO (W_loc_rev / W_loc_fwd) ===")
    piv2 = df.pivot_table(index="m", columns="act", values="asym_rev_over_fwd")
    print(piv2.round(3).to_string())
    print("\n=== N2a: CORRELATION corr(c_loc_fwd, c_sec) ===")
    piv3 = df.pivot_table(index="m", columns="act", values="corr_fwd_sec")
    print(piv3.round(3).to_string())


# ---------------------------------------------------------------------------
# N2b: Dimensional Scaling (d in {4, 8, 16, 32, 64}, fixed r = 4) & Audited Active-Subspace KMC
# ---------------------------------------------------------------------------
def psi_core(u: np.ndarray) -> np.ndarray:
    return np.sin(u[:, 0]) * np.cos(u[:, 1]) + 0.5 * np.sin(2.0 * u[:, 2]) - 0.3 * np.tanh(u[:, 3])


def y_core(X: np.ndarray, A: np.ndarray, kappa: float) -> np.ndarray:
    u = X @ A.T
    amp = np.sqrt(max(kappa, 0.0))
    return (psi_core(u) + amp * np.sign(u[:, 0]))[:, None]


def run_n2b_dim_scaling(n_seeds: int = 3):
    t0 = time.time()
    r = 4
    dims = [4, 8, 16, 32, 64]
    alpha = 2.0
    lam = 0.05
    eps = 0.15
    n_ref = 600
    n_stream = 1200
    kappa_m = 0.45
    taus_grid = np.logspace(-2, 1.5, 30)
    llc_grid = np.logspace(-2, 2.0, 25)

    rows_direct = []
    raw_euclid, raw_sens, raw_llc = [], [], []
    diag_rows = []

    for d in dims:
        for seed in range(n_seeds):
            rng = np.random.default_rng(2000 * d + 37 * seed + 5)
            A = make_A(d, r, rng)

            # Train expert MLP(d-128-128-1, ReLU) at kappa = -1
            Xtr = rng.standard_normal((20000, d))
            Ytr = y_core(Xtr, A, -1.0)
            expert = build_mlp(d, [128, 128], 1, torch.nn.ReLU).to(DEV)
            train_mlp(expert, Xtr, Ytr, epochs=1800, lr=1.5e-3, wd=0.0, bs=512, seed=seed)
            exp_mse = float(np.mean((predict_np(expert, Xtr[:2000]) - Ytr[:2000]) ** 2))

            # Train generalist static (mixed kappa)
            Xg = rng.standard_normal((20000, d))
            kg = rng.uniform(-1.0, 1.0, 20000)
            ug = Xg @ A.T
            Yg = (psi_core(ug) + np.sqrt(np.maximum(kg, 0.0)) * np.sign(ug[:, 0]))[:, None]
            static = build_mlp(d, [48, 48], 1, torch.nn.Tanh).to(DEV)
            train_mlp(static, Xg, Yg, epochs=1500, lr=1.5e-3, wd=1e-3, bs=512, seed=seed + 10)

            # Extract learned active subspace V_r and bottom null direction v_null from D_ref ONLY!
            X_ref = rng.standard_normal((n_ref, d))
            Y_ref_clean = y_core(X_ref, A, -1.0)
            F_ref = predict_np(expert, X_ref)
            J_ref = jacobian_np(expert, X_ref, 1)  # (n_ref, 1, d)
            V_act, evals = active_subspace_basis(J_ref, rank=r)
            # Bottom eigenvector of E[J^T J] (for d=4, there is no true nullspace, so skip S1/S2 nullspace for d=4 or use bottom evec)
            M_gram = np.einsum("nmi,nmj->ij", J_ref, J_ref) / len(J_ref)
            ev_asc, evec_asc = np.linalg.eigh(M_gram)
            v_null = evec_asc[:, 0]
            subspace_align = float(np.linalg.norm(A @ V_act, ord="fro") ** 2 / r)  # 1.0 = perfect recovery of ran(A^T)!

            # Train misaligned generalist static_m (for S2 when d > r)
            Xm = rng.standard_normal((20000, d))
            Ym = y_core(Xm, A, -1.0) + kappa_m * (Xm @ v_null)[:, None] + 0.5
            static_m = build_mlp(d, [48, 48], 1, torch.nn.Tanh).to(DEV)
            train_mlp(static_m, Xm, Ym, epochs=1500, lr=1.5e-3, wd=1e-3, bs=512, seed=seed + 20)

            # Data-driven Lipschitz constants estimated strictly from D_ref!
            # 1) Ambient Euclidean L_y
            L_y_amb = estimate_lipschitz_ref(X_ref, Y_ref_clean, mode="knn_quantile", q=0.99, k=15, inflate=1.15)
            # 2) Active-subspace L_y (using projected X_ref @ V_act!)
            L_y_sub = estimate_lipschitz_ref(X_ref @ V_act, Y_ref_clean, mode="knn_quantile", q=0.99, k=15, inflate=1.15)
            # True core Lip bound on psi(u): ||grad psi|| <= sqrt(1 + 1 + 0.09) = 1.446 (actually <= sqrt(1 + 1 + 0.09) = 1.45, exact max ~1.45)
            # Use true bound ~1.65 for clean comparison AND data-driven L_y_sub!
            L_y_true_core = 1.65

            # Diagnostic: ambient vs subspace nearest-neighbor distance on reference draws
            from scipy.spatial import cKDTree
            X_probe_ref = rng.standard_normal((400, d))
            nn_amb = float(np.mean(cKDTree(X_ref).query(X_probe_ref)[0]))
            nn_sub = float(np.mean(cKDTree(X_ref @ V_act).query(X_probe_ref @ V_act)[0]))
            w1_null_floor = w1_nd(X_ref[:300], X_probe_ref[:300])
            wc_null_floor = w1_nd(F_ref[:300], predict_np(expert, X_probe_ref[:300]))
            diag_rows.append(dict(
                d=d, seed=seed, exp_mse=exp_mse, subspace_align=subspace_align,
                nn_dist_amb=nn_amb, nn_dist_sub=nn_sub,
                w1_floor=w1_null_floor, wc_floor=wc_null_floor,
                L_y_amb=L_y_amb, L_y_sub=L_y_sub,
                eval_top4_min=float(evals[r - 1]), eval_null_max=float(evals[r]) if d > r else 0.0,
            ))

            # Define the 4 stream scenarios (matching N1!)
            # Note: for d == 4, there is NO nullspace (r == d), so we only evaluate S3 & S4 for d==4
            modes = []
            if d > r:
                modes.append(("S1-nullspace-aligned", "nullspace", -1.0, np.linspace(0, 4, 7), 0.0, static))
                modes.append(("S2-nullspace-misaligned", "nullspace", -1.0, np.linspace(0, 4, 7), kappa_m, static_m))
            modes.append(("S3-extrapolation", "scale", -1.0, np.linspace(0, 1.0, 9), 0.0, static))
            modes.append(("S4-pitchfork", "pitchfork", None, np.linspace(-1.0, 1.0, 11), 0.0, static))

            for scen_name, mode, kap_fix, rhos, km, st_mod in modes:
                Y_ref_sc = y_core(X_ref, A, -1.0) + (km * (X_ref @ v_null)[:, None] if km != 0 else 0.0)
                e_ref = np.linalg.norm(F_ref - Y_ref_sc, axis=1)
                e_ref_mean = float(np.mean(e_ref))
                tol = e_ref_mean + eps

                for r_idx, rho in enumerate(rhos):
                    kap = kap_fix if kap_fix is not None else float(rho)
                    rng_s = np.random.default_rng(70000 * d + 1000 * seed + 31 * r_idx + zlib.crc32(scen_name.encode()) % 97)
                    X = rng_s.standard_normal((n_stream, d))
                    if mode == "nullspace":
                        X = X + rho * v_null[None, :]
                    elif mode == "scale":
                        X = (1.0 + rho) * X
                    Y = y_core(X, A, kap) + (km * (X @ v_null)[:, None] if km != 0 else 0.0)
                    F = predict_np(expert, X)
                    S = predict_np(st_mod, X)
                    e = np.linalg.norm(F - Y, axis=1)
                    e_s = np.linalg.norm(S - Y, axis=1)
                    ds = oracle_delta(e, e_s, alpha)
                    cp = e <= e_s

                    # Distances (use 500-pt subsample for exact Euclidean OT in high d for speed & comparability)
                    w1 = w1_nd(X_ref[:400], X[:400])
                    w1c = w1_nd(F_ref, F)

                    # Ambient LLC (exact path sup on GPU!)
                    d_nn, nn_i = cKDTree(X_ref).query(X)
                    ksup = grad_norm_path_sup_1d_out(expert, X, X_ref[nn_i], n_grid=16)
                    LLC_amb = e_ref[nn_i] + (ksup + L_y_true_core) * np.maximum(d_nn, 1e-12)

                    # Raw grids for OracleTuned baselines
                    for tau in taus_grid:
                        re = evaluate("Euclid", gate_euclid(w1, tau, n_stream), e, e_s, alpha, tol, delta_star=ds)
                        raw_euclid.append(dict(d=d, scenario=scen_name, seed=seed, rho=rho, param=tau,
                                               delta=re.delta, check_rate=0.0, gap=re.gap))
                        rs = evaluate("Sens", gate_sens(w1c, tau, n_stream), e, e_s, alpha, tol, delta_star=ds)
                        raw_sens.append(dict(d=d, scenario=scen_name, seed=seed, rho=rho, param=tau,
                                             delta=rs.delta, check_rate=0.0, gap=rs.gap))
                    for t_l in np.unique(np.append(llc_grid, tol)):
                        gl, cl = gate_hybrid(np.ones(n_stream, dtype=bool), LLC_amb > t_l, cp)
                        rl = evaluate("LLC", gl, e, e_s, alpha, tol, checked=cl, lambda_check=0.0, delta_star=ds)
                        raw_llc.append(dict(d=d, scenario=scen_name, seed=seed, rho=rho, param=t_l,
                                            delta=rl.delta, check_rate=rl.check_rate, gap=rl.gap))

                    def add_p(pname, gp, chkp=None, extra=None):
                        ev = evaluate(pname, gp, e, e_s, alpha, tol, checked=chkp, lambda_check=lam, delta_star=ds)
                        row = dict(d=d, scenario=scen_name, seed=seed, rho=rho, policy=pname,
                                   net=ev.delta, gross=ev.delta + lam * ev.check_rate,
                                   check_rate=ev.check_rate, gap=ev.gap,
                                   fn_mass=ev.fn_mass, fp_mass=ev.fp_mass, oracle=ds)
                        if extra:
                            row.update(extra)
                        rows_direct.append(row)

                    add_p("Oracle", cp)
                    add_p("AlwaysOn", np.ones(n_stream, dtype=bool))

                    # 1. Ambient-KMC-3Way (isotropic Euclidean in R^d)
                    g_a, c_a, act_a, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref_sc, L_y_true_core, alpha, lam, cp)
                    add_p("Ambient-KMC-3Way", g_a, c_a, extra=dict(cert_rej=float(np.mean(act_a == 0))))

                    # 2. Active-Subspace-KMC-3Way (projected onto learned V_act, L_perp = 0, data-driven L_y_sub!)
                    g_s, c_s, act_s, _, _ = gate_kmc_3way(F, S, X, X_ref, Y_ref_sc, L_y_sub, alpha, lam, cp,
                                                          V=V_act, L_perp=0.0)
                    add_p("Subspace-KMC-3Way", g_s, c_s, extra=dict(cert_rej=float(np.mean(act_s == 0))))

                    # 3. Pure Sequential Ville Audit
                    g_q, c_q, _ = gate_sequential_audit(e, e_s, alpha, lam, check_pass=cp, seed=100 * seed + r_idx)
                    add_p("SeqAudit", g_q, c_q)

                    # 4. Audited Active-Subspace KMC-3Way (Dual-channel! Probe m=20 + falsification in V_act + reanchor!)
                    # Small slack tol_slack=0.08 absorbs imperfect V_act recovery in high d while catching misalignment/pitchfork!
                    g_as, c_as, i_as = gate_audited_kmc_3way(
                        F, S, X, Y, e, e_s, X_ref, Y_ref_sc, L_y_sub, alpha, lam,
                        check_pass=cp, m_probe=20, V=V_act, L_perp=0.0,
                        viol_frac_thresh=0.10, tol_slack=0.08, reanchor=True, seed=100 * seed + r_idx,
                    )
                    add_p("Audited-Subspace-KMC", g_as, c_as, extra=dict(falsified=int(i_as["falsified"])))

                    # 5. Audited Ambient KMC-3Way (ablation: without active subspace projection!)
                    g_aa, c_aa, i_aa = gate_audited_kmc_3way(
                        F, S, X, Y, e, e_s, X_ref, Y_ref_sc, L_y_true_core, alpha, lam,
                        check_pass=cp, m_probe=20, V=None, L_perp=None,
                        viol_frac_thresh=0.10, tol_slack=0.08, reanchor=True, seed=100 * seed + r_idx,
                    )
                    add_p("Audited-Ambient-KMC", g_aa, c_aa, extra=dict(falsified=int(i_aa["falsified"])))

            print(f"[N2b] d={d:2d} seed={seed} done (subspace_align={subspace_align:.4f}, nn_amb={nn_amb:.2f}, nn_sub={nn_sub:.2f}) t={time.time()-t0:.1f}s", flush=True)

    # Assemble BestGlobal baselines per (d, scenario)
    extra_bg = []
    for raw, name in [(raw_euclid, "Euclid-OracleTuned"),
                      (raw_sens, "Sens-OracleTuned"),
                      (raw_llc, "LLC-OracleTuned")]:
        dfr = pd.DataFrame(raw)
        dfr["net"] = dfr["delta"] - lam * dfr["check_rate"]
        m = dfr.groupby(["d", "scenario", "param"])["net"].mean().reset_index()
        b = m.loc[m.groupby(["d", "scenario"])["net"].idxmax(), ["d", "scenario", "param"]]
        out = dfr.merge(b, on=["d", "scenario", "param"])
        out["policy"] = name
        out["gross"] = out["delta"]
        extra_bg.append(out[["d", "scenario", "seed", "rho", "policy", "net", "gross", "check_rate", "gap"]])

    df_all = pd.concat([pd.DataFrame(rows_direct)] + extra_bg, ignore_index=True)
    df_all.to_csv(os.path.join(OUT, "n2b_dim_scaling_streams.csv"), index=False)
    pd.DataFrame(diag_rows).to_csv(os.path.join(OUT, "n2b_dim_diagnostics.csv"), index=False)

    # Summary table
    rep_m = df_all.groupby(["d", "scenario", "policy", "seed"]).agg(
        net=("net", "mean"), check_rate=("check_rate", "mean"), falsified=("falsified", "mean")
    ).reset_index()
    summ = rep_m.groupby(["d", "scenario", "policy"]).agg(
        net_mean=("net", "mean"), net_se=("net", lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x)))),
        chk_mean=("check_rate", "mean"), fals_rate=("falsified", "mean")
    ).reset_index()
    # Add GC vs Euclid-OracleTuned
    gcs = []
    for _, row in summ.iterrows():
        sub = summ[(summ.d == row.d) & (summ.scenario == row.scenario)]
        orc = sub.loc[sub.policy == "Oracle", "net_mean"].iloc[0]
        euc = sub.loc[sub.policy == "Euclid-OracleTuned", "net_mean"].iloc[0]
        gcs.append((row.net_mean - euc) / (orc - euc) if (orc - euc) > 1e-9 else np.nan)
    summ["gc_vs_euclid_ot"] = gcs
    summ.to_csv(os.path.join(OUT, "n2b_dim_scaling_summary.csv"), index=False)

    print("\n=== N2b: DIMENSIONAL DIAGNOSTICS ===")
    print(pd.DataFrame(diag_rows).groupby("d")[["exp_mse", "subspace_align", "nn_dist_amb", "nn_dist_sub",
                                                "w1_floor", "wc_floor", "L_y_sub"]].mean().round(4).to_string())
    print("\n=== N2b: NET DELTA BY DIMENSION & SCENARIO ===")
    for scen, g in summ.groupby("scenario"):
        print(f"\n--- {scen} (net_mean) ---")
        print(g.pivot_table(index="policy", columns="d", values="net_mean").round(4).to_string())
        print(f"--- {scen} (check_rate) ---")
        print(g.pivot_table(index="policy", columns="d", values="chk_mean").round(3).to_string())


if __name__ == "__main__":
    t_start = time.time()
    run_n2a_tangent_collapse(n_seeds=3)
    run_n2b_dim_scaling(n_seeds=3)
    print(f"\n[ALL NEURAL PHASE 2 COMPLETE] total time = {time.time() - t_start:.1f}s")
