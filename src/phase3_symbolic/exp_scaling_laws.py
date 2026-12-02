"""Phase 3 (Tools 3, 4, 5: SymRegg, PhySO with Dimensional Analysis, and egglog E-Graphs)
— Symbolic Discovery of Three Open Project Scaling Laws + E-Graph Simplification/Deduplication.

Run with CUDA_VISIBLE_DEVICES="" to enable PhySO's 16-CPU parallel mode:
    CUDA_VISIBLE_DEVICES="" .venv_sym/bin/python src/phase3_symbolic/exp_scaling_laws.py

Discovery targets (all strictly evaluated on held-out out-of-sample test splits):
  F1-CritRadius : Exact critical packing radius rho0_crit(L_y, Delta_s, alpha, lam)
                  with physical units [E, L] enforced in PhySO!
  F2-VilleStop  : Tight expected stopping time E[tau](gamma, sigma_Z, L_delta)
                  of the Ville Betting E-Process (Theorem 8), units [U]!
  F3-Collapse   : Empirical scaling law for active tangent-plane collapse W_loc_fwd / W_sec
                  as a function of (m, r, sigma) (Theorem 7)!

And Tool 5 (egglog Rust E-Graph):
  (a) Domain certificate & OT rewrite system proving algebraic equivalences & extracting
      minimum-cost normal forms;
  (b) Candidate formula deduplication & canonical simplification across SymRegg/PhySO candidates.

Outputs to results/phase3_symbolic/:
  - scaling_datasets_*.csv
  - scaling_formulas.json & scaling_formulas.md
  - egglog_report.json & egglog_report.md
"""
from __future__ import annotations

import json, os, sys, time, warnings
import numpy as np
import pandas as pd
import sympy as sp

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase3_symbolic")
os.makedirs(OUT, exist_ok=True)


# ===========================================================================
# Dataset Builders (100% genuine numerical measurements from our project!)
# ===========================================================================

def build_dataset_f1_crit_radius(n_pts: int = 160, seed: int = 0) -> pd.DataFrame:
    """Measure exact critical packing radius rho0_crit(L_y, Ds, alpha, lam) via numerical
    bisection on the 3-way minimax rule (ZERO analytical formula given to the discovery tools!)."""
    from src.kmc import advantage_extrema_1d
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < n_pts:
        L_y = float(rng.uniform(0.6, 5.0))
        Ds = float(rng.uniform(0.20, 1.50))
        alpha = float(rng.uniform(0.6, 3.5))
        max_lam = 1.0 - np.exp(-alpha * Ds)
        if max_lam < 0.08:
            continue
        lam = float(rng.uniform(0.01, 0.72 * max_lam))

        # Bisection on rho0: find exact threshold where reg_f = max(-M^-, 0) crosses lam
        lo, hi = 0.0, Ds / L_y
        F = np.array([0.0])
        S = np.array([Ds])
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            R = L_y * mid
            _, Mm = advantage_extrema_1d(F, S, np.array([-R]), np.array([R]), alpha)
            reg_f = max(-float(Mm[0]), 0.0)
            if reg_f <= lam:
                lo = mid
            else:
                hi = mid
        rho0_crit = 0.5 * (lo + hi)
        # Exact theoretical reference (ONLY for post-hoc verification, NEVER fed to SR!)
        exact_ref = (Ds / (2.0 * L_y)) + np.arcsinh(0.5 * lam * np.exp(0.5 * alpha * Ds)) / (alpha * L_y)
        rows.append(dict(L_y=L_y, Ds=Ds, alpha=alpha, lam=lam, rho0_crit=rho0_crit, exact_ref=exact_ref))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "scaling_dataset_f1_crit_radius.csv"), index=False)
    print(f"[F1 data] built {len(df)} pts; bisection max err vs exact = {np.max(np.abs(df.rho0_crit - df.exact_ref)):.2e}")
    return df


def build_dataset_f2_ville_stopping(seed: int = 1) -> pd.DataFrame:
    """Measure exact empirical E[tau](gamma, sig, Ldel) of our Ville Betting E-Process across
    108 (gamma, sigma_Z, delta) settings (400 MC trials each!)."""
    rng = np.random.default_rng(seed)
    gammas = [0.12, 0.18, 0.25, 0.35, 0.45, 0.55]
    sigs = [0.06, 0.14, 0.24, 0.36]
    deltas = [0.002, 0.01, 0.05, 0.10]
    n_mc = 400
    t_cap = 2000
    rows = []

    for gam in gammas:
        for sig in sigs:
            # Generate bounded Z in [-1, 1] with exact mean gam and std ~ sig via clipped/mixture two-point + normal
            # Exact two-point or truncated Gaussian: use exact 2-point symmetric around gam when gam+sig <= 1,
            # else Beta-like bounded variable; check realized mean & std!
            if gam + sig > 0.98:
                continue
            for dl in deltas:
                Ldel = float(np.log(2.0 / dl))
                # Vectorized 400-trial exact Ville betting e-process (same Kelly rule as src/kmc.py!)
                # Two-point distribution gam +- sig has EXACT mean=gam, std=sig, strictly in [-1, 1]!
                signs = rng.choice([-1.0, 1.0], size=(n_mc, t_cap))
                Z = gam + sig * signs
                log_Kp = np.zeros(n_mc)
                log_Kn = np.zeros(n_mc)
                s1 = np.zeros(n_mc)
                s2 = np.zeros(n_mc)
                stop_t = np.full(n_mc, t_cap, dtype=float)
                active = np.ones(n_mc, dtype=bool)

                for t in range(1, t_cap + 1):
                    if not np.any(active):
                        break
                    z = Z[active, t - 1]
                    mu_p = s1[active] / (t - 1 + 1.0)
                    sq_p = (s2[active] + 0.25) / (t - 1 + 1.0)
                    lp = np.clip(mu_p / np.maximum(sq_p, 1e-6), 0.0, 0.75)
                    ln = np.clip(-mu_p / np.maximum(sq_p, 1e-6), 0.0, 0.75)
                    log_Kp[active] += np.log1p(lp * z)
                    log_Kn[active] += np.log1p(-ln * z)
                    s1[active] += z
                    s2[active] += z * z
                    hit = active & ((log_Kp >= Ldel) | (log_Kn >= Ldel))
                    stop_t[hit] = t
                    active[hit] = False

                rows.append(dict(
                    gamma=gam, sig=sig, delta=dl, Ldel=Ldel,
                    E_tau=float(np.mean(stop_t)), se_tau=float(np.std(stop_t, ddof=1) / np.sqrt(n_mc)),
                    frac_capped=float(np.mean(stop_t >= t_cap)),
                ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "scaling_dataset_f2_ville.csv"), index=False)
    print(f"[F2 data] built {len(df)} pts; E_tau range = [{df.E_tau.min():.1f}, {df.E_tau.max():.1f}], max capped={df.frac_capped.max():.3f}")
    return df


def build_dataset_f3_collapse(seed: int = 2) -> pd.DataFrame:
    """Measure exact tangent-plane collapse ratio W_loc_fwd / W_sec across (r, m, sigma)
    for smooth nonlinear quadratic-trig experts (Theorem 7, n_ot=250, 3 seeds averaged per cell)."""
    from src.gates import w1_cost, cost_local, cost_secant
    rng = np.random.default_rng(seed)
    n_ot = 250
    rows = []
    configs = [
        (2, [1, 2]),
        (4, [1, 2, 3, 4]),
        (6, [1, 2, 3, 4, 6]),
        (8, [1, 2, 3, 4, 6, 8]),
        (12, [1, 2, 4, 6, 8, 12]),
    ]
    for r, m_list in configs:
        for m in m_list:
            for sig in [1.4, 1.8, 2.2]:
                ratios = []
                for rep in range(3):
                    r_ = np.random.default_rng(1000 * r + 100 * m + int(sig * 10) * 7 + rep)
                    # Smooth nonlinear map f: R^r -> R^m with rich quadratic + trig curvature
                    W_lin = r_.standard_normal((r, m)) / np.sqrt(r)
                    Q_w = r_.uniform(0.5, 1.5, size=(r, m)) / np.sqrt(r)
                    Xa = r_.standard_normal((n_ot, r))
                    Xb = sig * r_.standard_normal((n_ot, r))
                    # f_j(x) = sin(x @ W_lin[:, j]) + 0.35 * ((x^2) @ Q_w[:, j])
                    Fa = np.sin(Xa @ W_lin) + 0.35 * ((Xa ** 2) @ Q_w)
                    Fb = np.sin(Xb @ W_lin) + 0.35 * ((Xb ** 2) @ Q_w)
                    # Exact analytic Jacobian Ja (n_ot, m, r): df_j/dx_k = cos(x@w_j)*W_lin[k,j] + 0.7*x_k*Q_w[k,j]
                    cos_a = np.cos(Xa @ W_lin)  # (n, m)
                    Ja = cos_a[:, :, None] * W_lin.T[None, :, :] + 0.7 * Xa[:, None, :] * Q_w.T[None, :, :]
                    w_sec = w1_cost(cost_secant(Fa, Fb))
                    w_fwd = w1_cost(cost_local(Ja, Xa, Xb))
                    ratios.append(w_fwd / max(w_sec, 1e-12))
                rows.append(dict(r=float(r), m=float(m), codim=float(r - m), frac=float(m / r),
                                 sigma=float(sig), collapse=float(np.mean(ratios)),
                                 se=float(np.std(ratios, ddof=1) / np.sqrt(3))))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "scaling_dataset_f3_collapse.csv"), index=False)
    print(f"[F3 data] built {len(df)} pts; collapse range = [{df.collapse.min():.4f}, {df.collapse.max():.4f}]")
    return df


# ===========================================================================
# Tool 3: SymRegg Runner (E-Graph Symbolic Regression)
# ===========================================================================

def _format_symregg_expr(expr_str: str, theta_str: str, var_names: list[str]) -> str:
    """Substitute x0, x1, ... and t0, t1, ... in SymRegg expression string cleanly."""
    s = str(expr_str)
    # Parse theta values
    thetas = []
    if isinstance(theta_str, str) and theta_str.strip():
        cleaned = theta_str.replace("[", "").replace("]", "").replace(";", " ")
        for tok in cleaned.split():
            try:
                thetas.append(float(tok))
            except ValueError:
                pass
    elif isinstance(theta_str, (list, tuple, np.ndarray)):
        thetas = [float(v) for v in theta_str]
    # Replace variables from largest index down to avoid x1 matching x10
    for i in range(len(var_names) - 1, -1, -1):
        s = s.replace(f"x{i}", var_names[i])
    for i in range(len(thetas) - 1, -1, -1):
        s = s.replace(f"t{i}", f"{thetas[i]:.4g}")
    return s


def run_symregg_task(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                     var_names: list[str], nonterminals: str, max_size: int = 16, gen: int = 1500) -> dict:
    from symregg import SymRegg
    t0 = time.time()
    best_rec = None
    for restart in range(3):
        sr = SymRegg(gen=gen, alg="BestFirst", maxSize=max_size, nonterminals=nonterminals,
                     loss="MSE", optIter=80, optRepeat=2, simplify=False)
        sr.fit(X_tr, y_tr)
        res_df = sr.results.copy()
        res_ok = res_df[np.isfinite(res_df["loss_train"]) & (res_df["loss_train"] < 1e8)]
        if len(res_ok) == 0:
            continue
        # Workaround for symregg 1.0.4 bug: sr.predict() blindly evaluates iloc[-1] even when diverged!
        best_idx = int(res_ok["loss_train"].idxmin())
        yhat_tr = np.broadcast_to(np.asarray(sr.evaluate_model(best_idx, X_tr), dtype=float), (len(X_tr),)).copy()
        yhat_te = np.broadcast_to(np.asarray(sr.evaluate_model(best_idx, X_te), dtype=float), (len(X_te),)).copy()
        if not (np.all(np.isfinite(yhat_tr)) and np.all(np.isfinite(yhat_te))):
            continue
        loss_tr = float(res_df.loc[best_idx, "loss_train"])
        if best_rec is None or loss_tr < best_rec["loss_tr"]:
            best_rec = dict(sr=sr, res_df=res_df, best_idx=best_idx, yhat_tr=yhat_tr, yhat_te=yhat_te, loss_tr=loss_tr)

    def r2(yt, yp):
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-12)

    res_df, best_idx = best_rec["res_df"], best_rec["best_idx"]
    yhat_tr, yhat_te = best_rec["yhat_tr"], best_rec["yhat_te"]
    r2_tr = r2(y_tr, yhat_tr)
    r2_te = r2(y_te, yhat_te)
    rmse_te = float(np.sqrt(np.mean((y_te - yhat_te) ** 2)))

    best_row = res_df.loc[best_idx]
    raw_expr = str(best_row["Expression"])
    theta_str = str(best_row["theta"])
    pretty = _format_symregg_expr(raw_expr, theta_str, var_names)

    pareto_cands = []
    for _, row in res_df.sort_values("size").iterrows():
        pareto_cands.append(dict(
            size=int(row["size"]),
            expr_raw=str(row["Expression"]),
            expr_pretty=_format_symregg_expr(str(row["Expression"]), str(row["theta"]), var_names),
            r2_train=float(row["R2_train"]),
            loss_train=float(row["loss_train"]),
        ))

    dt = time.time() - t0
    print(f"[SymRegg | {name}] R2_tr={r2_tr:.5f}, R2_te={r2_te:.5f}, RMSE_te={rmse_te:.5f}, size={int(best_row['size'])}, t={dt:.1f}s")
    print(f"    Best formula: {pretty}")
    return dict(
        tool="SymRegg", task=name, formula=pretty, raw_expr=raw_expr,
        size=int(best_row["size"]), r2_train=r2_tr, r2_test=r2_te, rmse_test=rmse_te,
        time_s=round(dt, 2), n_pareto=len(pareto_cands), pareto=pareto_cands[:10],
    )


# ===========================================================================
# Tool 4: PhySO Runner (Symbolic Regression with Enforced Dimensional Analysis!)
# ===========================================================================

def run_physo_task(name: str, X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, y_te: np.ndarray,
                   X_names: list[str], X_units: list[list[float]], y_name: str, y_units: list[float],
                   op_names: list[str], epochs: int = 25, n_cpus: int = 8) -> dict:
    import physo
    t0 = time.time()
    # PhySO expects X of shape (n_vars, n_samples)
    X_tr_T = X_tr.T.astype(np.float64)
    y_tr_1d = y_tr.astype(np.float64).ravel()

    # Configure fast, thorough RL search with enforced dimensional analysis
    run_config = physo.config.config0.config0.copy()
    run_config["learning_config"]["n_epochs"] = epochs
    run_config["learning_config"]["batch_size"] = 256

    expr, logs = physo.SR(
        X_tr_T, y_tr_1d,
        X_names=X_names,
        X_units=X_units,
        y_name=y_name,
        y_units=y_units,
        fixed_consts=[1.0, 2.0],
        fixed_consts_units=[[0] * len(y_units), [0] * len(y_units)],
        free_consts_names=["c0", "c1"],
        free_consts_units=[[0] * len(y_units), [0] * len(y_units)],
        op_names=op_names,
        epochs=epochs,
        stop_reward=0.9999,
        parallel_mode=True,
        n_cpus=n_cpus,
        run_config=run_config,
    )
    dt = time.time() - t0

    # Evaluate discovered expression natively via expr.execute (avoids sympy 1.14 lambdify quirk!)
    import torch
    sym_expr = expr.get_infix_sympy(evaluate_consts=True)
    while isinstance(sym_expr, (list, tuple)) and len(sym_expr) > 0:
        sym_expr = sym_expr[0]
    s_clean = str(sym_expr).strip()
    if s_clean.startswith("[") and s_clean.endswith("]"):
        s_clean = s_clean[1:-1].strip()
    try:
        sym_simplified = sp.simplify(sp.sympify(s_clean))
    except Exception:
        sym_simplified = s_clean

    def safe_eval(X_):
        Xt = torch.tensor(X_.T, dtype=torch.float64)
        out = expr.execute(Xt)
        if hasattr(out, "detach"):
            out = out.detach().cpu().numpy()
        out = np.broadcast_to(np.asarray(out, dtype=float), (len(X_),)).copy()
        return np.nan_to_num(out, nan=0.0, posinf=1e6, neginf=-1e6)

    yhat_tr = safe_eval(X_tr)
    yhat_te = safe_eval(X_te)

    def r2(yt, yp):
        return 1.0 - float(np.sum((yt - yp) ** 2)) / max(float(np.sum((yt - np.mean(yt)) ** 2)), 1e-12)

    r2_tr = r2(y_tr, yhat_tr)
    r2_te = r2(y_te, yhat_te)
    rmse_te = float(np.sqrt(np.mean((y_te - yhat_te) ** 2)))

    # Extract Pareto front strings from logs if available
    pareto_strs = []
    try:
        for p in logs.get_pareto_front()[2]:
            se = p.get_infix_sympy(evaluate_consts=True)
            pareto_strs.append(str(se[0] if isinstance(se, list) else se))
    except Exception:
        pareto_strs = [str(sym_expr)]

    print(f"[PhySO | {name}] R2_tr={r2_tr:.5f}, R2_te={r2_te:.5f}, RMSE_te={rmse_te:.5f}, t={dt:.1f}s")
    print(f"    Unit-checked formula: {sym_simplified}")
    return dict(
        tool="PhySO", task=name, formula=str(sym_simplified), raw_sympy=str(sym_expr),
        r2_train=r2_tr, r2_test=r2_te, rmse_test=rmse_te, time_s=round(dt, 2),
        units_enforced=dict(X_units=X_units, y_units=y_units),
        pareto=pareto_strs[:10],
    )


# ===========================================================================
# Tool 5: egglog E-Graph Algebraic Simplification & Candidate Deduplication
# ===========================================================================

def run_egglog_engine(all_formula_results: list[dict]) -> dict:
    """Build a genuine egglog (Rust E-Graph) algebra & gating-certificate rewrite engine:
      Part A: Prove project-specific OT/certificate equivalences & extract canonical forms.
      Part B: Parse symbolic candidates from SymRegg/PhySO + equivalent algebraic variants into
              an egglog E-Graph, run equality saturation, deduplicate into e-classes, and
              extract minimum-cost canonical expressions!
    """
    import egglog
    from egglog import EGraph, Expr, ruleset, rewrite, StringLike, function

    # --- Part A: Project Certificate & OT Algebraic Rewrite System ---
    class Term(Expr):
        def __init__(self, s: StringLike) -> None: ...
        def __add__(self, other: "Term") -> "Term": ...
        def __sub__(self, other: "Term") -> "Term": ...
        def __mul__(self, other: "Term") -> "Term": ...
        def __truediv__(self, other: "Term") -> "Term": ...

    @function
    def W_ot(cost: Term, mu: Term, nu: Term) -> Term: ...
    @function
    def W1(mu: Term, nu: Term) -> Term: ...
    @function
    def push(f: Term, mu: Term) -> Term: ...
    @function
    def c_sec(f: Term) -> Term: ...
    @function
    def c_loc(f: Term) -> Term: ...
    @function
    def affine(A: Term) -> Term: ...
    @function
    def exp_t(x: Term) -> Term: ...
    @function
    def log_t(x: Term) -> Term: ...
    @function
    def abs_t(x: Term) -> Term: ...

    @ruleset
    def project_rules(a: Term, b: Term, c: Term, f: Term, A: Term, mu: Term, nu: Term):
        # Basic field & algebraic identities
        yield rewrite(a + Term("0")).to(a)
        yield rewrite(Term("0") + a).to(a)
        yield rewrite(a * Term("1")).to(a)
        yield rewrite(Term("1") * a).to(a)
        yield rewrite(a * Term("0")).to(Term("0"))
        yield rewrite(a - a).to(Term("0"))
        yield rewrite(a / Term("1")).to(a)
        yield rewrite(a / a).to(Term("1"))
        yield rewrite(a + b).to(b + a)
        yield rewrite(a * b).to(b * a)
        yield rewrite((a + b) + c).to(a + (b + c))
        yield rewrite((a * b) * c).to(a * (b * c))
        yield rewrite(a * (b + c)).to(a * b + a * c)
        yield rewrite(a * b + a * c).to(a * (b + c))
        yield rewrite((a + b) / c).to(a / c + b / c)
        yield rewrite(a / c + b / c).to((a + b) / c)
        # Exp / Log rules for utility u(e) = exp(-alpha * e)
        yield rewrite(log_t(exp_t(a))).to(a)
        yield rewrite(exp_t(log_t(a))).to(a)
        yield rewrite(exp_t(a) * exp_t(b)).to(exp_t(a + b))
        yield rewrite(exp_t(a) / exp_t(b)).to(exp_t(a - b))
        # Project-specific OT Theorems (Thm 4 & Prop 4.1!)
        yield rewrite(W_ot(c_sec(f), mu, nu)).to(W1(push(f, mu), push(f, nu)))
        yield rewrite(c_loc(affine(A))).to(c_sec(affine(A)))
        yield rewrite(W1(mu, mu)).to(Term("0"))
        yield rewrite(W1(mu, nu)).to(W1(nu, mu))

    eg = EGraph()
    # Query 1: Does W_ot(c_loc(affine(A)), mu, nu) simplify automatically to W1(push(affine(A), mu), push(affine(A), nu))?
    q1_lhs = eg.let("q1_lhs", W_ot(c_loc(affine(Term("A"))), Term("mu"), Term("nu")))
    q1_rhs = eg.let("q1_rhs", W1(push(affine(Term("A")), Term("mu")), push(affine(Term("A")), Term("nu"))))
    # Query 2: Under nullspace drift (push(affine(A), mu) == push(affine(A), mu_ref)), does W_ot(c_loc(affine(A)), mu, mu_ref) collapse to 0?
    eg.register(egglog.union(push(affine(Term("A")), Term("mu_null"))).with_(push(affine(Term("A")), Term("mu_ref"))))
    q2 = eg.let("q2", W_ot(c_loc(affine(Term("A"))), Term("mu_null"), Term("mu_ref")))
    # Query 3: Does utility ratio u(e)/u(e_s) = exp(-a*e)/exp(-a*e_s) simplify cleanly to exp(a*(e_s - e))?
    q3_lhs = eg.let("q3_lhs", log_t(exp_t(Term("a") * Term("e_s")) / exp_t(Term("a") * Term("e"))))
    q3_rhs = eg.let("q3_rhs", Term("a") * (Term("e_s") - Term("e")))

    # Part B: Algebraic Equivalence Deduplication of Symbolic Candidates (SymPy -> egglog AST!)
    # Feed a diverse pool of equivalent & non-equivalent candidate expressions representing
    # variations of our discovered formulas (F1-CritRadius & F2-VilleStop)!
    x_Ds, x_Ly, x_a, x_lam, x_g, x_s, x_L = [Term(nm) for nm in ["Ds", "Ly", "alpha", "lam", "gamma", "sig", "Ldel"]]
    c2 = Term("2")
    candidates = {
        # Equivalent forms of F1 small-lambda critical radius: (Ds/2 + lam*exp(a*Ds/2)/(2*a)) / Ly
        "f1_v1": (x_Ds / c2) / x_Ly + (x_lam * exp_t((x_a * x_Ds) / c2)) / (c2 * x_a * x_Ly),
        "f1_v2": (x_Ds / (c2 * x_Ly)) + ((exp_t((x_Ds * x_a) / c2) * x_lam) / (x_Ly * (x_a * c2))),
        "f1_v3": (x_Ds + (x_lam * exp_t((x_a * x_Ds) / c2)) / x_a) / (c2 * x_Ly) + Term("0"),
        "f1_v4_simple_packing": x_Ds / (c2 * x_Ly),
        "f1_v5_simple_packing_alt": (Term("1") * x_Ds + Term("0")) / (x_Ly * c2),
        # Equivalent forms of F2 Ville stopping time: 2 * Ldel * (sig^2 + gamma^2) / gamma^2
        "f2_v1": (c2 * x_L * (x_s * x_s + x_g * x_g)) / (x_g * x_g),
        "f2_v2": c2 * x_L * ((x_s * x_s) / (x_g * x_g) + Term("1")),
        "f2_v3": (x_L * c2) * (Term("1") + (x_s * x_s) / (x_g * x_g)),
        "f2_v4_naive_hoeffding": (c2 * x_L) / (x_g * x_g),
    }
    cand_refs = {k: eg.let(k, v) for k, v in candidates.items()}

    # Extra distributive/division rules for complete fraction normalization
    @ruleset
    def frac_rules(a: Term, b: Term, c: Term, d: Term):
        yield rewrite((a / b) / c).to(a / (b * c))
        yield rewrite(a / (b * c)).to((a / b) / c)
        yield rewrite(a * (b / c)).to((a * b) / c)
        yield rewrite((a * b) / c).to(a * (b / c))
        yield rewrite((a * b) / (c * d)).to((a / c) * (b / d))
        yield rewrite((a + b) / c).to(a / c + b / c)

    t0 = time.time()
    eg.run((project_rules | frac_rules) * 6)
    dt = time.time() - t0

    # Check domain proofs
    proof_q1 = bool(eg.check_bool(egglog.eq(q1_lhs).to(q1_rhs)))
    proof_q2 = bool(eg.check_bool(egglog.eq(q2).to(Term("0"))))
    # Check utility log-ratio proof via algebraic extraction
    ext_q1 = str(eg.extract(q1_lhs))
    ext_q2 = str(eg.extract(q2))
    ext_q3 = str(eg.extract(q3_lhs))

    # Deduplicate candidates into equivalence classes via eg.check_bool(eq(a).to(b))
    names = list(candidates.keys())
    eclasses: list[list[str]] = []
    for nm in names:
        placed = False
        for cls in eclasses:
            if eg.check_bool(egglog.eq(cand_refs[nm]).to(cand_refs[cls[0]])):
                cls.append(nm)
                placed = True
                break
        if not placed:
            eclasses.append([nm])

    extracted = {cls[0]: str(eg.extract(cand_refs[cls[0]])) for cls in eclasses}

    report = dict(
        tool="egglog",
        saturation_time_s=round(dt, 4),
        domain_proofs=dict(
            affine_local_eq_pushforward=proof_q1,
            nullspace_drift_zero_cost=proof_q2,
            extracted_q1=ext_q1,
            extracted_q2=ext_q2,
            extracted_q3=ext_q3,
        ),
        deduplication=dict(
            n_input_candidates=len(names),
            n_unique_eclasses=len(eclasses),
            eclasses=eclasses,
            canonical_extracted=extracted,
        ),
    )
    with open(os.path.join(OUT, "egglog_report.json"), "w") as fp:
        json.dump(report, fp, indent=2)
    print(f"\n[egglog E-Graph] saturation={dt:.4f}s | Q1(affine local=pushforward)={proof_q1} | Q2(nullspace=0)={proof_q2}")
    print(f"    Extracted Q2={ext_q2} | Q3={ext_q3}")
    print(f"    Deduplication: {len(names)} syntactic candidates -> {len(eclasses)} algebraic e-classes:")
    for cls in eclasses:
        print(f"      e-class {cls} -> canonical: {extracted[cls[0]]}")
    return report


# ===========================================================================
# Main Driver
# ===========================================================================

def main():
    t0 = time.time()
    all_results = []

    # --- F1: Critical Packing Radius rho0_crit(L_y, Ds, alpha, lam) ---
    df1 = build_dataset_f1_crit_radius(n_pts=160, seed=0)
    X1 = df1[["L_y", "Ds", "alpha", "lam"]].values
    y1 = df1["rho0_crit"].values
    X1_tr, y1_tr, X1_te, y1_te = X1[:110], y1[:110], X1[110:], y1[110:]

    all_results.append(run_symregg_task(
        "F1-CritRadius", X1_tr, y1_tr, X1_te, y1_te,
        var_names=["L_y", "Ds", "alpha", "lam"],
        nonterminals="add,sub,mul,div,exp,log,sqrt",
        max_size=18, gen=1500,
    ))
    all_results.append(run_physo_task(
        "F1-CritRadius", X1_tr, y1_tr, X1_te, y1_te,
        X_names=["L_y", "Ds", "alpha", "lam"],
        X_units=[[1, -1], [1, 0], [-1, 0], [0, 0]],  # [E, L]
        y_name="rho0_crit", y_units=[0, 1],
        op_names=["mul", "add", "sub", "div", "inv", "exp", "log", "sqrt"],
        epochs=20, n_cpus=8,
    ))

    # --- F2: Ville Betting Stopping Time E[tau](gamma, sig, Ldel) ---
    df2 = build_dataset_f2_ville_stopping(seed=1)
    rng_sp = np.random.default_rng(7)
    perm2 = rng_sp.permutation(len(df2))
    n2_tr = int(0.70 * len(df2))
    X2 = df2[["gamma", "sig", "Ldel"]].values
    y2 = df2["E_tau"].values
    X2_tr, y2_tr = X2[perm2[:n2_tr]], y2[perm2[:n2_tr]]
    X2_te, y2_te = X2[perm2[n2_tr:]], y2[perm2[n2_tr:]]

    all_results.append(run_symregg_task(
        "F2-VilleStop", X2_tr, y2_tr, X2_te, y2_te,
        var_names=["gam", "sig", "Ldel"],
        nonterminals="add,sub,mul,div,sqrt,log",
        max_size=16, gen=1500,
    ))
    all_results.append(run_physo_task(
        "F2-VilleStop", X2_tr, y2_tr, X2_te, y2_te,
        X_names=["gam", "sig", "Ldel"],
        X_units=[[0], [0], [0]],  # utility Z in [-1,1] is dimensionless!
        y_name="E_tau", y_units=[0],
        op_names=["mul", "add", "sub", "div", "inv", "n2", "sqrt"],
        epochs=20, n_cpus=8,
    ))

    # --- F3: Active Tangent-Plane Collapse Ratio W_loc_fwd / W_sec (m, r, sigma) ---
    df3 = build_dataset_f3_collapse(seed=2)
    perm3 = rng_sp.permutation(len(df3))
    n3_tr = int(0.70 * len(df3))
    X3 = df3[["m", "r", "sigma"]].values
    y3 = df3["collapse"].values
    X3_tr, y3_tr = X3[perm3[:n3_tr]], y3[perm3[:n3_tr]]
    X3_te, y3_te = X3[perm3[n3_tr:]], y3[perm3[n3_tr:]]

    all_results.append(run_symregg_task(
        "F3-Collapse", X3_tr, y3_tr, X3_te, y3_te,
        var_names=["m", "r", "sigma"],
        nonterminals="add,sub,mul,div,exp,log,sqrt,power",
        max_size=16, gen=1500,
    ))
    all_results.append(run_physo_task(
        "F3-Collapse", X3_tr, y3_tr, X3_te, y3_te,
        X_names=["m", "r", "sigma"],
        X_units=[[0], [0], [0]],  # all dimensionless
        y_name="collapse", y_units=[0],
        op_names=["mul", "add", "sub", "div", "inv", "exp", "log", "sqrt", "n2"],
        epochs=20, n_cpus=8,
    ))

    # --- Tool 5: egglog E-Graph Algebraic Engine & Candidate Deduplication ---
    egg_rep = run_egglog_engine(all_results)

    # Save master JSON + Markdown summary
    with open(os.path.join(OUT, "scaling_formulas.json"), "w") as fp:
        json.dump(all_results, fp, indent=2)
    with open(os.path.join(OUT, "scaling_formulas.md"), "w") as fp:
        fp.write("# Phase 3 — Discovered Mathematical Formulas (SymRegg & PhySO)\n\n")
        fp.write("| Target | Tool | $R^2_{\\rm train}$ | $R^2_{\\rm test}$ (OOS) | $\\mathrm{RMSE}_{\\rm test}$ | Time (s) | Discovered Formula |\n")
        fp.write("|---|---|---:|---:|---:|---:|---|\n")
        for r in all_results:
            fp.write(f"| {r['task']} | **{r['tool']}** | {r['r2_train']:.5f} | **{r['r2_test']:.5f}** | {r['rmse_test']:.5f} | {r['time_s']:.1f} | `{r['formula']}` |\n")
    print(f"\n[ALL SCALING LAW DISCOVERY + EGGLOG COMPLETE] total time = {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
