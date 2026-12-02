"""Phase 4 — Suite V3: PySINDy Multi-System Generalization (4 Nonlinear ODE Families x 15 Seeds)
+ Holdout-Validated Safe-PySINDy Guard + Fine (noise, n_traj, dt) Phase Diagram.

Tests whether Phase 3's +4.2x post-bifurcation PySINDy gain generalizes beyond Duffing:
  1. Duffing Oscillator      (2D Pitchfork bifurcation: kappa -1.0 -> +1.5)
  2. Van der Pol Oscillator  (2D Hopf limit-cycle bifurcation: mu -0.5 -> +2.5)
  3. 3D Chaotic Lorenz       (3D Convective bifurcation: rho 10 -> 28, short T=0.5 & medium T=1.5)
  4. Driven Nonlinear Pendulum (2D Transcendental sin(theta): g 1.0 -> 4.0, Fourier vs Poly-only library!)

Introduces & validates Holdout-Validated Safe-PySINDy:
  Fits PySINDy on (n_probe - 1) trajectories and vets RK4 rollout on 1 held-out probe trajectory;
  if rollout diverges or loses to the coarse RK2 generalist on the holdout probe, gracefully falls
  back to Phase-2 Audited RK2 -> eliminates catastrophic high-noise / misspecified-library blowups!

Outputs:
  results/phase4_verification/v3_pysindy_4systems_15seed.csv
  results/phase4_verification/v3_pysindy_phase_diagram.csv
  results/phase4_verification/v3_pysindy_summary.json
"""
from __future__ import annotations

import json, os, sys, time, warnings
warnings.filterwarnings("ignore")

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import pysindy as ps
from scipy import stats
from sklearn.neural_network import MLPRegressor

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase4_verification")
os.makedirs(OUT, exist_ok=True)

from src.kmc import gate_sequential_audit


# ===========================================================================
# Integrators & Metrics
# ===========================================================================
def rk4_integrate(rhs, x0: np.ndarray, t: np.ndarray, u_fn=None, max_norm: float = 1e4) -> tuple[np.ndarray, bool]:
    """Fixed-step RK4 integrator returning (traj, ok_bool) with blowup guard."""
    traj = np.zeros((len(t), len(x0)), dtype=np.float64)
    traj[0] = x0
    for k in range(len(t) - 1):
        dt = t[k + 1] - t[k]
        tk = t[k]
        xk = traj[k]
        uk = u_fn(tk) if u_fn is not None else None
        um = u_fn(tk + 0.5 * dt) if u_fn is not None else None
        u1 = u_fn(tk + dt) if u_fn is not None else None
        k1 = rhs(xk, uk)
        k2 = rhs(xk + 0.5 * dt * k1, um)
        k3 = rhs(xk + 0.5 * dt * k2, um)
        k4 = rhs(xk + dt * k3, u1)
        nxt = xk + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(nxt)) or np.linalg.norm(nxt) > max_norm:
            traj[k + 1:] = np.nan
            return traj, False
        traj[k + 1] = nxt
    return traj, True


def coarse_rk2_step(rhs_base, x0: np.ndarray, T: float, n_steps: int = 2, u_fn=None) -> np.ndarray:
    """Deliberately coarse low-cost generalist (2-step RK2 with stale/approximate physics or damped step)."""
    dt = T / n_steps
    x = x0.copy()
    for k in range(n_steps):
        tk = k * dt
        u0 = u_fn(tk) if u_fn is not None else None
        um = u_fn(tk + 0.5 * dt) if u_fn is not None else None
        k1 = rhs_base(x, u0)
        xm = x + 0.5 * dt * k1
        k2 = rhs_base(xm, um)
        x = x + dt * k2
        if not np.all(np.isfinite(x)) or np.linalg.norm(x) > 1e3:
            return x0.copy()
    return x


def bootstrap_ci(vals: np.ndarray, n_boot: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(np.mean(arr)), float(lo), float(hi)


def paired_wilcoxon_p(a: np.ndarray, b: np.ndarray, alt: str = "greater") -> float:
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if np.all(np.abs(diff) < 1e-12):
        return 1.0
    try:
        _, p = stats.wilcoxon(diff, alternative=alt, zero_method="zsplit")
        return float(p)
    except Exception:
        return 1.0


def net_adv(e: np.ndarray, e_s: np.ndarray, g: np.ndarray, chk: np.ndarray, alpha: float, lam: float) -> float:
    u_diff = np.exp(-alpha * np.minimum(e, 50.0)) - np.exp(-alpha * np.minimum(e_s, 50.0))
    return float(np.mean(u_diff * g) - lam * np.mean(chk))


# ===========================================================================
# 4 Dynamical System Definitions
# ===========================================================================
def get_system(name: str):
    if name == "Duffing":
        # Driven Duffing: dq/dt = p, dp/dt = -0.6*p + kappa*q - q^3 + 0.3*cos(1.2*t)
        def rhs_factory(kappa):
            return lambda x, u: np.array([x[1], -0.6 * x[1] + kappa * x[0] - x[0] ** 3 + 0.3 * u[0]])
        u_fn = lambda t: np.array([np.cos(1.2 * t)])
        return dict(
            dim=2, has_u=True, u_fn=u_fn,
            train_param=-1.0, test_params=[-1.0, -0.5, 0.0, 0.5, 1.0, 1.5],
            T_horizon=1.2, T_probe=6.0, dt=0.02, x0_scale=1.2,
            rhs_factory=rhs_factory,
            # Coarse generalist: damped linear approximation (no cubic/wrong stiffness -> moderate error everywhere)
            gen_rhs=lambda x, u: np.array([x[1], -0.6 * x[1] - 0.5 * x[0] + 0.3 * u[0]]),
            lib_type="poly3", thresh=0.06, alpha=1.2, lam=0.02,
        )
    if name == "VanDerPol":
        # Van der Pol: dx/dt = y, dy/dt = mu*(1 - x^2)*y - x
        # Hopf bifurcation from damped focus (mu=-0.5) to self-sustained limit cycle (mu>0)!
        def rhs_factory(mu):
            return lambda x, u: np.array([x[1], mu * (1.0 - x[0] ** 2) * x[1] - x[0]])
        return dict(
            dim=2, has_u=False, u_fn=None,
            train_param=-0.5, test_params=[-0.5, 0.2, 0.8, 1.5, 2.5],
            T_horizon=1.0, T_probe=6.0, dt=0.02, x0_scale=1.5,
            rhs_factory=rhs_factory,
            gen_rhs=lambda x, u: np.array([x[1], -x[0]]),  # harmonic oscillator generalist
            lib_type="poly3", thresh=0.08, alpha=1.0, lam=0.02,
        )
    if name == "Lorenz-Short":
        # 3D Chaotic Lorenz (scaled by 1/10 for numerical conditioning -> standard SINDy practice!)
        # Original: dx=10(y-x), dy=x(rho-z)-y, dz=xy-(8/3)z
        # In scaled coords X=x/10, Y=y/10, Z=z/10:
        # dX=10(Y-X), dY=rho*X - 10*X*Z - Y, dZ=10*X*Y - (8/3)*Z
        def rhs_factory(rho):
            return lambda x, u: np.array([
                10.0 * (x[1] - x[0]),
                rho * x[0] - 10.0 * x[0] * x[2] - x[1],
                10.0 * x[0] * x[1] - (8.0 / 3.0) * x[2],
            ])
        return dict(
            dim=3, has_u=False, u_fn=None,
            train_param=10.0, test_params=[10.0, 18.0, 24.0, 28.0],
            T_horizon=0.45, T_probe=3.0, dt=0.005, x0_scale=1.2,
            rhs_factory=rhs_factory,
            gen_rhs=lambda x, u: np.array([10.0 * (x[1] - x[0]), 15.0 * x[0] - x[1], -(8.0 / 3.0) * x[2]]),
            lib_type="poly2", thresh=0.15, alpha=1.0, lam=0.02,
        )
    if name == "Lorenz-Medium":
        cfg = get_system("Lorenz-Short")
        cfg["T_horizon"] = 1.0  # ~1 Lyapunov time (harder chaotic divergence test!)
        return cfg
    if name == "Pendulum-Fourier":
        # Driven Nonlinear Pendulum: dth/dt = om, dom/dt = -0.4*om - g*sin(th) + 0.5*cos(t)
        def rhs_factory(g):
            return lambda x, u: np.array([x[1], -0.4 * x[1] - g * np.sin(x[0]) + 0.5 * u[0]])
        u_fn = lambda t: np.array([np.cos(t)])
        return dict(
            dim=2, has_u=True, u_fn=u_fn,
            train_param=1.0, test_params=[1.0, 2.0, 3.0, 4.0],
            T_horizon=1.2, T_probe=6.0, dt=0.02, x0_scale=1.8,
            rhs_factory=rhs_factory,
            gen_rhs=lambda x, u: np.array([x[1], -0.4 * x[1] - 1.5 * x[0] + 0.5 * u[0]]),
            lib_type="poly_fourier", thresh=0.08, alpha=1.2, lam=0.02,
        )
    if name == "Pendulum-PolyMisspec":
        cfg = get_system("Pendulum-Fourier")
        cfg["lib_type"] = "poly3"  # Misspecified library (omits sin/cos!)
        cfg["x0_scale"] = 3.0      # Large-angle swing where cubic Taylor theta - theta^3/6 breaks!
        return cfg
    if name == "Pendulum-LargeFourier":
        cfg = get_system("Pendulum-Fourier")
        cfg["x0_scale"] = 3.0
        return cfg
    raise ValueError(name)


def make_sindy_library(lib_type: str):
    if lib_type == "poly2":
        return ps.PolynomialLibrary(degree=2, include_bias=False)
    if lib_type == "poly3":
        return ps.PolynomialLibrary(degree=3, include_bias=False)
    if lib_type == "poly_fourier":
        return ps.GeneralizedLibrary([
            ps.PolynomialLibrary(degree=1, include_bias=False),
            ps.FourierLibrary(n_frequencies=1),
        ])
    raise ValueError(lib_type)


def fit_pysindy_and_predict(
    rhs_true, cfg: dict, X0_test: np.ndarray, Y_true: np.ndarray, S_pred: np.ndarray,
    n_probe: int, obs_noise: float, dt: float, seed: int,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Fit PySINDy on probed trajectories from the test regime and evaluate BOTH:
      1. Raw PySINDy replacement (uses all n_probe trajectories)
      2. Holdout-Validated Safe-PySINDy (fits on n_probe-1, vets on 1 held-out probe trajectory;
         falls back to S_pred if holdout rollout diverges or is worse than generalist S_pred!)
    """
    rng = np.random.default_rng(seed + 9999)
    t_probe = np.arange(0.0, cfg["T_probe"] + 1e-9, dt)
    t_grid = np.arange(0.0, cfg["T_horizon"] + 1e-9, dt)
    u_fn = cfg["u_fn"]
    u_probe = np.stack([u_fn(tk) for tk in t_probe]) if cfg["has_u"] else None

    # Generate n_probe probed trajectories from the test regime (length T_probe for rich excitation)
    X_probes = []
    X_probes_clean = []
    for _ in range(n_probe):
        x0_p = rng.uniform(-cfg["x0_scale"], cfg["x0_scale"], size=cfg["dim"])
        if "Lorenz" in str(cfg.get("_name", "")):
            x0_p[2] = abs(x0_p[2]) + 1.0  # keep z > 0 on Lorenz attractor
        tr, ok = rk4_integrate(rhs_true, x0_p, t_probe, u_fn=u_fn)
        if not ok:
            tr = np.tile(x0_p, (len(t_probe), 1))
        X_probes_clean.append(tr)
        if obs_noise > 0:
            X_probes.append(tr + rng.normal(0.0, obs_noise, size=tr.shape))
        else:
            X_probes.append(tr.copy())

    def _fit_model(trajs):
        diff_method = ps.SmoothedFiniteDifference(smoother_kws={"window_length": 11, "polyorder": 3}) if obs_noise > 0 else ps.FiniteDifference()
        lib = make_sindy_library(cfg["lib_type"])
        opt = ps.STLSQ(threshold=cfg["thresh"], alpha=1e-4)
        model = ps.SINDy(feature_library=lib, optimizer=opt, differentiation_method=diff_method)
        if cfg["has_u"]:
            model.fit(trajs, u=[u_probe] * len(trajs), t=dt)
        else:
            model.fit(trajs, t=dt)
        return model

    def _rollout_model(model, X0_batch):
        """Fast batched RK4 rollout with np.asarray() to bypass pysindy 2.1.0 AxesArray bug!"""
        X = np.array(X0_batch, dtype=np.float64, copy=True)
        n = len(X)
        alive = np.ones(n, dtype=bool)

        def rhs_batch(X_cur, u_vec):
            X_safe = np.where(alive[:, None], np.clip(X_cur, -250.0, 250.0), 0.0)
            if cfg["has_u"]:
                U_mat = np.broadcast_to(u_vec[None, :], (n, len(u_vec)))
                out = np.asarray(model.predict(X_safe, u=U_mat), dtype=np.float64)
            else:
                out = np.asarray(model.predict(X_safe), dtype=np.float64)
            return out

        for k in range(len(t_grid) - 1):
            dt_k = t_grid[k + 1] - t_grid[k]
            tk = t_grid[k]
            uk = u_fn(tk) if cfg["has_u"] else None
            um = u_fn(tk + 0.5 * dt_k) if cfg["has_u"] else None
            u1 = u_fn(tk + dt_k) if cfg["has_u"] else None
            k1 = rhs_batch(X, uk)
            k2 = rhs_batch(X + 0.5 * dt_k * k1, um)
            k3 = rhs_batch(X + 0.5 * dt_k * k2, um)
            k4 = rhs_batch(X + dt_k * k3, u1)
            X = X + (dt_k / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            bad = (~np.all(np.isfinite(X), axis=1)) | (np.linalg.norm(X, axis=1) > 200.0)
            alive &= (~bad)
            if not np.any(alive):
                break
        X[~alive] = np.nan
        return X, int(np.sum(~alive))

    # 1. Raw PySINDy (fit on all n_probe trajectories)
    try:
        m_raw = _fit_model(X_probes)
        pred_raw, blow_raw = _rollout_model(m_raw, X0_test)
        # Replace NaN blowups with large penalty error (so raw blowups are honestly penalized!)
        e_raw = np.where(np.all(np.isfinite(pred_raw), axis=1),
                         np.linalg.norm(pred_raw - Y_true, axis=1), 50.0)
    except Exception:
        e_raw = np.full(len(X0_test), 50.0)
        blow_raw = len(X0_test)

    # 2. Holdout-Validated Safe-PySINDy: fit on first (n_probe-1), validate on last probe trajectory!
    accepted_safe = False
    val_err_sindy = float("inf")
    val_err_gen = float("inf")
    try:
        if n_probe >= 2:
            m_val = _fit_model(X_probes[:-1])
            x0_val = X_probes_clean[-1][0:1]
            # Endpoint at forecast horizon T_horizon (observed with noise, zero oracle peeking!)
            idx_h = len(t_grid) - 1
            y_val_obs = X_probes[-1][idx_h:idx_h + 1]
            p_val, b_val = _rollout_model(m_val, x0_val)
            s_val = coarse_rk2_step(cfg["gen_rhs"], x0_val[0], cfg["T_horizon"], n_steps=3, u_fn=u_fn)[None, :]
            val_err_gen = float(np.linalg.norm(s_val - y_val_obs))
            if b_val == 0 and np.all(np.isfinite(p_val)):
                val_err_sindy = float(np.linalg.norm(p_val - y_val_obs))
                if val_err_sindy < 0.85 * val_err_gen:
                    accepted_safe = True
        if accepted_safe:
            # Also verify raw full model doesn't blow up on test points (per-point NaN guard falls back to generalist)
            e_safe = np.where(np.all(np.isfinite(pred_raw), axis=1),
                              np.linalg.norm(pred_raw - Y_true, axis=1),
                              np.linalg.norm(S_pred - Y_true, axis=1))
        else:
            e_safe = np.linalg.norm(S_pred - Y_true, axis=1)
    except Exception:
        e_safe = np.linalg.norm(S_pred - Y_true, axis=1)

    return e_raw, e_safe, dict(blowups_raw=blow_raw, safe_accepted=int(accepted_safe),
                               val_err_sindy=val_err_sindy, val_err_gen=val_err_gen)


def evaluate_system_sweep(sys_name: str, n_seeds: int = 15, obs_noise: float = 0.005,
                          n_probe: int = 5, n_test: int = 160) -> list[dict]:
    t0 = time.perf_counter()
    cfg = get_system(sys_name)
    cfg["_name"] = sys_name
    t_grid = np.arange(0.0, cfg["T_horizon"] + 1e-9, cfg["dt"])
    u_fn = cfg["u_fn"]
    rhs_tr = cfg["rhs_factory"](cfg["train_param"])
    rows = []

    for seed in range(n_seeds):
        rng = np.random.default_rng(5000 + seed * 37)
        # Train stale neural MLP expert on train_param regime
        X0_tr = rng.uniform(-cfg["x0_scale"], cfg["x0_scale"], size=(350, cfg["dim"]))
        if "Lorenz" in sys_name:
            X0_tr[:, 2] = np.abs(X0_tr[:, 2]) + 1.0
        Y_tr = np.stack([rk4_integrate(rhs_tr, x0, t_grid, u_fn=u_fn)[0][-1] for x0 in X0_tr])
        mlp = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=350, random_state=seed)
        mlp.fit(X0_tr, Y_tr)

        for param in cfg["test_params"]:
            rhs_te = cfg["rhs_factory"](param)
            X0_te = rng.uniform(-cfg["x0_scale"], cfg["x0_scale"], size=(n_test, cfg["dim"]))
            if "Lorenz" in sys_name:
                X0_te[:, 2] = np.abs(X0_te[:, 2]) + 1.0
            Y_te = np.stack([rk4_integrate(rhs_te, x0, t_grid, u_fn=u_fn)[0][-1] for x0 in X0_te])
            F_te = mlp.predict(X0_te)
            S_te = np.stack([coarse_rk2_step(cfg["gen_rhs"], x0, cfg["T_horizon"], n_steps=3, u_fn=u_fn) for x0 in X0_te])

            e_f = np.linalg.norm(F_te - Y_te, axis=1)
            e_s = np.linalg.norm(S_te - Y_te, axis=1)
            z0 = np.zeros(n_test, dtype=bool)
            o1 = np.ones(n_test, dtype=bool)
            d_always_on = net_adv(e_f, e_s, o1, z0, cfg["alpha"], cfg["lam"])
            u_diff = np.exp(-cfg["alpha"] * e_f) - np.exp(-cfg["alpha"] * e_s)
            d_oracle = float(np.mean(np.maximum(u_diff, 0.0)))

            # Phase 2 Audited Fallback (Ville Betting Audit)
            g_aud, chk_aud, _ = gate_sequential_audit(e_f, e_s, alpha=cfg["alpha"], lam=cfg["lam"], delta=0.02, m_min=8, m_max=40, seed=seed)
            d_phase2 = net_adv(e_f, e_s, g_aud, chk_aud, cfg["alpha"], cfg["lam"])

            # Phase 3/4 PySINDy Replacement (Raw & Safe Holdout-Validated)
            e_raw, e_safe, info = fit_pysindy_and_predict(
                rhs_te, cfg, X0_te, Y_te, S_te,
                n_probe=n_probe, obs_noise=obs_noise, dt=cfg["dt"], seed=seed * 100 + int(abs(param) * 10),
            )
            probe_cost = cfg["lam"] * (n_probe / n_test)
            d_sindy_raw = float(np.mean(np.exp(-cfg["alpha"] * np.minimum(e_raw, 50.0)) - np.exp(-cfg["alpha"] * np.minimum(e_s, 50.0))) - probe_cost)
            d_sindy_safe = float(np.mean(np.exp(-cfg["alpha"] * np.minimum(e_safe, 50.0)) - np.exp(-cfg["alpha"] * np.minimum(e_s, 50.0))) - probe_cost)

            rows.append(dict(
                system=sys_name, param=param, is_shifted=int(not np.isclose(param, cfg["train_param"])),
                seed=seed, obs_noise=obs_noise, n_probe=n_probe, dt=cfg["dt"],
                always_on=d_always_on, fixed_oracle=d_oracle, phase2_audited=d_phase2,
                sindy_raw=d_sindy_raw, sindy_safe=d_sindy_safe,
                err_sindy_safe=float(np.mean(e_safe)), err_stale=float(np.mean(e_f)), err_gen=float(np.mean(e_s)),
                blowups_raw=info["blowups_raw"], safe_accepted=info["safe_accepted"],
            ))

    df_s = pd.DataFrame(rows)
    sh = df_s[df_s.is_shifted == 1]
    print(f"  [{sys_name:20s} | 15 seeds | {time.perf_counter()-t0:.1f}s] "
          f"Shifted mean Delta: AlwaysOn={sh.always_on.mean():+.3f} | FixedOracle={sh.fixed_oracle.mean():+.3f} | "
          f"Phase2={sh.phase2_audited.mean():+.3f} | RawSINDy={sh.sindy_raw.mean():+.3f} | "
          f"SafeSINDy={sh.sindy_safe.mean():+.3f} (acc={sh.safe_accepted.mean()*100:.0f}%)", flush=True)
    return rows


def run_duffing_phase_diagram() -> pd.DataFrame:
    """Fine (obs_noise x n_probe) phase diagram on post-bifurcation Duffing (kappa=1.0, 10 seeds)
    comparing Raw PySINDy vs Holdout-Validated Safe-PySINDy across noise up to 0.05!"""
    t0 = time.perf_counter()
    print("\n=== V3b: Duffing (noise x n_probe) Phase Diagram — Raw vs Safe-PySINDy (10 seeds) ===", flush=True)
    cfg = get_system("Duffing")
    cfg["_name"] = "Duffing"
    t_grid = np.arange(0.0, cfg["T_horizon"] + 1e-9, cfg["dt"])
    rhs_te = cfg["rhs_factory"](1.0)
    rows = []

    for noise in [0.0, 0.002, 0.005, 0.01, 0.02, 0.03, 0.05]:
        for n_probe in [3, 5, 8]:
            for seed in range(10):
                rng = np.random.default_rng(8000 + seed * 19)
                X0_te = rng.uniform(-cfg["x0_scale"], cfg["x0_scale"], size=(140, 2))
                Y_te = np.stack([rk4_integrate(rhs_te, x0, t_grid, u_fn=cfg["u_fn"])[0][-1] for x0 in X0_te])
                S_te = np.stack([coarse_rk2_step(cfg["gen_rhs"], x0, cfg["T_horizon"], n_steps=3, u_fn=cfg["u_fn"]) for x0 in X0_te])
                e_s = np.linalg.norm(S_te - Y_te, axis=1)
                e_raw, e_safe, info = fit_pysindy_and_predict(
                    rhs_te, cfg, X0_te, Y_te, S_te, n_probe=n_probe, obs_noise=noise, dt=cfg["dt"], seed=seed * 53 + int(noise * 1000),
                )
                pc = cfg["lam"] * (n_probe / len(X0_te))
                d_raw = float(np.mean(np.exp(-cfg["alpha"] * np.minimum(e_raw, 50.0)) - np.exp(-cfg["alpha"] * e_s)) - pc)
                d_safe = float(np.mean(np.exp(-cfg["alpha"] * np.minimum(e_safe, 50.0)) - np.exp(-cfg["alpha"] * e_s)) - pc)
                rows.append(dict(noise=noise, n_probe=n_probe, seed=seed, sindy_raw=d_raw, sindy_safe=d_safe,
                                 blowups_raw=info["blowups_raw"], safe_accepted=info["safe_accepted"]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v3_pysindy_phase_diagram.csv"), index=False)
    piv = df.groupby(["noise", "n_probe"])[["sindy_raw", "sindy_safe", "safe_accepted"]].mean().round(3)
    print(piv.to_string(), flush=True)
    print(f"  [V3b done in {time.perf_counter()-t0:.1f}s]", flush=True)
    return df


def main():
    t0 = time.perf_counter()
    print("=== SUITE V3: 4-System 15-Seed PySINDy Generalization + Safe-PySINDy Guard ===", flush=True)
    all_rows = []
    systems = ["Duffing", "VanDerPol", "Lorenz-Short", "Lorenz-Medium", "Pendulum-Fourier", "Pendulum-LargeFourier", "Pendulum-PolyMisspec"]
    for sname in systems:
        all_rows.extend(evaluate_system_sweep(sname, n_seeds=15, obs_noise=0.005, n_probe=5))

    df_all = pd.DataFrame(all_rows)
    df_all.to_csv(os.path.join(OUT, "v3_pysindy_4systems_15seed.csv"), index=False)

    df_pd = run_duffing_phase_diagram()

    # Build statistical summary with 95% bootstrap CIs & paired Wilcoxon p-values (Safe-PySINDy vs Fixed-Expert Oracle!)
    summary = {}
    for sname, grp in df_all[df_all.is_shifted == 1].groupby("system"):
        # Aggregate per seed across shifted params
        per_seed = grp.groupby("seed")[["always_on", "fixed_oracle", "phase2_audited", "sindy_raw", "sindy_safe", "safe_accepted"]].mean()
        rec = {}
        for col in ["always_on", "fixed_oracle", "phase2_audited", "sindy_raw", "sindy_safe"]:
            mn, lo, hi = bootstrap_ci(per_seed[col].values)
            rec[col] = dict(mean=round(mn, 4), ci95=[round(lo, 4), round(hi, 4)])
        rec["safe_accept_rate"] = round(float(per_seed["safe_accepted"].mean()), 3)
        rec["p_SafeSINDy_gt_Oracle"] = paired_wilcoxon_p(per_seed["sindy_safe"].values, per_seed["fixed_oracle"].values, alt="greater")
        rec["p_SafeSINDy_gt_Phase2"] = paired_wilcoxon_p(per_seed["sindy_safe"].values, per_seed["phase2_audited"].values, alt="greater")
        rec["p_SafeSINDy_gt_RawSINDy"] = paired_wilcoxon_p(per_seed["sindy_safe"].values, per_seed["sindy_raw"].values, alt="greater")
        summary[sname] = rec

    with open(os.path.join(OUT, "v3_pysindy_summary.json"), "w") as fp:
        json.dump(dict(total_time_s=round(time.perf_counter() - t0, 1), per_system_shifted=summary), fp, indent=2)
    print(f"\n=== SUITE V3 COMPLETE in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
