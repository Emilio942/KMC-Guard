"""Phase 4 — Suite V4: 20-Seed Publication-Grade Neural, 2D-CNN & Large-Scale Real-World GPU Verification.

Runs on RTX 3060 GPU (.venv12) in parallel with CPU Suite V2 (limiting CPU threads to 4).
Independently verifies across 20 seeds with 95% bootstrap CIs & paired Wilcoxon signed-rank tests:
  V4a-1  Theorem 7 Fixed-Rank Tangent-Plane Collapse (r=8, m in {1,2,4,8,16}, d=32, 20 seeds)
  V4a-2  Theorem 9 Ambient-Dimension Scaling (d in {4,8,16,32,64,128}, r=4, 20 seeds, cov + target shift)
  V4b    Real 2D CNN on UCI Digits (20 seeds): Clean, Rotation 30/60/90, Noise 0.4/0.8, LabelSwap 30%/100%
  V4c    Large-Scale Real California Housing (20,640 samples, 20 seeds): 4 geographic latitude bands,
         High-Income OOD, Target-Side Bubble Crash + Breast Cancer + Diabetes + L_hat misspecification sweep!

Outputs:
  results/phase4_verification/v4a_collapse_20seed.csv
  results/phase4_verification/v4a_dim_scaling_20seed.csv
  results/phase4_verification/v4b_cnn_digits_20seed.csv
  results/phase4_verification/v4c_real_tabular_20seed.csv
  results/phase4_verification/v4c_ly_sensitivity_20seed.csv
  results/phase4_verification/v4_summary_and_stats.json
"""
from __future__ import annotations

import json, os, sys, time, warnings
warnings.filterwarnings("ignore")

os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"

import numpy as np
import pandas as pd
import ot
import torch
import torch.nn as nn
from scipy import stats
from scipy.ndimage import rotate as nd_rotate
from sklearn.datasets import load_digits, load_diabetes, load_breast_cancer, fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase4_verification")
os.makedirs(OUT, exist_ok=True)

from src.kmc import (
    estimate_lipschitz_ref,
    estimate_noise_sigma_ref,
    active_subspace_basis,
    gate_kmc_3way,
    gate_sequential_audit,
    gate_audited_kmc_3way,
    gate_auto_audited_kmc,
    calibrate_ref_thresholds,
)

torch.set_num_threads(4)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===========================================================================
# Shared metrics & statistical inference (95% bootstrap CIs + Wilcoxon p)
# ===========================================================================
def net_advantage(e: np.ndarray, e_s: np.ndarray, g: np.ndarray, checked: np.ndarray,
                  alpha: float, lam: float) -> float:
    u_diff = np.exp(-alpha * e) - np.exp(-alpha * e_s)
    return float(np.mean(u_diff * g) - lam * np.mean(checked))


def oracle_advantage(e: np.ndarray, e_s: np.ndarray, alpha: float) -> float:
    u_diff = np.exp(-alpha * e) - np.exp(-alpha * e_s)
    return float(np.mean(np.maximum(u_diff, 0.0)))


def governance_capture(delta: float, delta_always_on: float, delta_oracle: float) -> float:
    best_fixed = max(0.0, delta_always_on)
    gap = delta_oracle - best_fixed
    if gap <= 1e-8:
        return 1.0 if delta >= best_fixed - 1e-6 else 0.0
    return float((delta - best_fixed) / gap)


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


def emd_cost(C: np.ndarray) -> float:
    n, m = C.shape
    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = np.full(m, 1.0 / m, dtype=np.float64)
    return float(ot.emd2(a, b, np.ascontiguousarray(C, dtype=np.float64), numItermax=200000))


def eval_all_gates(
    F_ref, S_ref, X_ref, Y_ref, F_te, S_te, X_te, Y_te,
    alpha: float, lam: float, L_y: float, sigma: float = 0.0,
    V: np.ndarray | None = None, seed: int = 0,
    is_prob: bool = False,
) -> dict[str, dict[str, float]]:
    """Run standardized zero-leakage comparison of all gating families on (X_te, Y_te)."""
    if is_prob:
        # Classification: L1 probability error ||p - onehot||_1 / 2 in [0, 1]
        e_ref = 0.5 * np.sum(np.abs(F_ref - Y_ref), axis=1)
        e_s_ref = 0.5 * np.sum(np.abs(S_ref - Y_ref), axis=1)
        e_te = 0.5 * np.sum(np.abs(F_te - Y_te), axis=1)
        e_s_te = 0.5 * np.sum(np.abs(S_te - Y_te), axis=1)
    else:
        F_r2 = F_ref[:, None] if F_ref.ndim == 1 else F_ref
        S_r2 = S_ref[:, None] if S_ref.ndim == 1 else S_ref
        Y_r2 = Y_ref[:, None] if Y_ref.ndim == 1 else Y_ref
        F_t2 = F_te[:, None] if F_te.ndim == 1 else F_te
        S_t2 = S_te[:, None] if S_te.ndim == 1 else S_te
        Y_t2 = Y_te[:, None] if Y_te.ndim == 1 else Y_te
        e_ref = np.linalg.norm(F_r2 - Y_r2, axis=1)
        e_s_ref = np.linalg.norm(S_r2 - Y_r2, axis=1)
        e_te = np.linalg.norm(F_t2 - Y_t2, axis=1)
        e_s_te = np.linalg.norm(S_t2 - Y_t2, axis=1)

    chk_pass = e_te <= e_s_te
    n_te = len(e_te)
    z0 = np.zeros(n_te, dtype=bool)
    o1 = np.ones(n_te, dtype=bool)

    d_on = net_advantage(e_te, e_s_te, o1, z0, alpha, lam)
    d_off = 0.0
    d_orc = oracle_advantage(e_te, e_s_te, alpha)

    # Unsupervised W1 pushforward baseline (calibrated strictly on D_ref!)
    F_r_2d = F_ref[:, None] if F_ref.ndim == 1 else F_ref
    F_t_2d = F_te[:, None] if F_te.ndim == 1 else F_te
    # Subsample for fast exact EMD
    rng = np.random.default_rng(seed)
    idx_r = rng.choice(len(F_r_2d), min(200, len(F_r_2d)), replace=False)
    idx_t = rng.choice(len(F_t_2d), min(200, len(F_t_2d)), replace=False)
    # Calibrate null split-half W1 on D_ref
    half = len(idx_r) // 2
    C_null = np.linalg.norm(F_r_2d[idx_r[:half], None, :] - F_r_2d[None, idx_r[half:], :], axis=2)
    w1_null = emd_cost(C_null)
    C_shift = np.linalg.norm(F_r_2d[idx_r, None, :] - F_t_2d[None, idx_t, :], axis=2)
    w1_shift = emd_cost(C_shift)
    g_w1 = o1 if (w1_shift <= 2.2 * max(w1_null, 1e-4)) else z0
    d_w1 = net_advantage(e_te, e_s_te, g_w1, z0, alpha, lam)

    # Subsample reference anchors to at most 400 for clean O(n*400) KMC evaluation
    if len(X_ref) > 400:
        iref = rng.choice(len(X_ref), 400, replace=False)
        Xr_s, Yr_s, Fr_s = X_ref[iref], Y_ref[iref], F_ref[iref]
    else:
        Xr_s, Yr_s, Fr_s = X_ref, Y_ref, F_ref

    # KMC-3Way
    g_kmc, chk_kmc, _, _, _ = gate_kmc_3way(
        F_te, S_te, X_te, Xr_s, Yr_s, L_y=L_y, alpha=alpha, lam=lam,
        check_pass=chk_pass, sigma=sigma, V=V,
    )
    d_kmc = net_advantage(e_te, e_s_te, g_kmc, chk_kmc, alpha, lam)

    # Ville Betting Sequential Audit (Thm 8)
    g_vil, chk_vil, info_vil = gate_sequential_audit(
        e_te, e_s_te, alpha=alpha, lam=lam, check_pass=chk_pass,
        delta=0.02, m_min=10, m_max=min(120, n_te), seed=seed,
    )
    d_vil = net_advantage(e_te, e_s_te, g_vil, chk_vil, alpha, lam)

    # Audited-KMC-3Way
    m_prb = min(20, max(8, n_te // 15))
    g_akmc, chk_akmc, info_akmc = gate_audited_kmc_3way(
        F_te, S_te, X_te, Y_te, e_te, e_s_te, Xr_s, Yr_s, L_y=L_y, alpha=alpha, lam=lam,
        check_pass=chk_pass, m_probe=m_prb, sigma=sigma, V=V,
        viol_frac_thresh=0.10, tol_slack=0.05, delta_audit=0.02, seed=seed,
    )
    d_akmc = net_advantage(e_te, e_s_te, g_akmc, chk_akmc, alpha, lam)

    # Auto-Audited-KMC (strictly calibration-only LOO router!)
    Sr_s = S_ref if len(X_ref) <= 400 else S_ref[iref]
    g_auto, chk_auto, info_auto = gate_auto_audited_kmc(
        F_te, S_te, X_te, Y_te, e_te, e_s_te, Xr_s, Yr_s, F_ref=Fr_s, S_ref=Sr_s,
        L_y=L_y, alpha=alpha, lam=lam, check_pass=chk_pass, m_probe=m_prb,
        sigma=sigma, V=V, delta_audit=0.02, seed=seed,
    )
    d_auto = net_advantage(e_te, e_s_te, g_auto, chk_auto, alpha, lam)

    out = {}
    for nm, dv, chkr in [
        ("AlwaysOn", d_on, 0.0),
        ("AlwaysFallback", d_off, 0.0),
        ("Oracle", d_orc, 0.0),
        ("Unsupervised-W1", d_w1, 0.0),
        ("KMC-3Way", d_kmc, float(np.mean(chk_kmc))),
        ("Ville-SeqAudit", d_vil, float(np.mean(chk_vil))),
        ("Audited-KMC-3Way", d_akmc, float(np.mean(chk_akmc))),
        ("Auto-Audited-KMC", d_auto, float(np.mean(chk_auto))),
    ]:
        out[nm] = dict(delta=dv, gc=governance_capture(dv, d_on, d_orc), check_rate=chkr)
    return out


# ===========================================================================
# Models (GPU)
# ===========================================================================
class SmoothMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int, hidden: int = 128, depth: int = 3):
        super().__init__()
        layers = [nn.Linear(d_in, hidden), nn.SiLU()]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.SiLU()]
        layers.append(nn.Linear(hidden, d_out))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class ResMLP(nn.Module):
    def __init__(self, d_in: int, d_out: int = 1, hidden: int = 128):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.SiLU())
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.act = nn.SiLU()
        self.head = nn.Linear(hidden, d_out)

    def forward(self, x):
        h = self.inp(x)
        h = self.act(h + self.b1(h))
        h = self.act(h + self.b2(h))
        return self.head(h)


class DigitsCNN(nn.Module):
    """Real 2D Convolutional Neural Network for 8x8 UCI Digits."""
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 4x4
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(2),  # 2x2 -> 256
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(256, 64), nn.SiLU(), nn.Linear(64, 10))

    def forward(self, x):
        return self.head(self.features(x))


def train_torch_reg(model: nn.Module, X_tr: np.ndarray, Y_tr: np.ndarray,
                    epochs: int = 220, lr: float = 2e-3, wd: float = 1e-4, batch: int = 256) -> nn.Module:
    model = model.to(DEVICE)
    Xt = torch.tensor(X_tr, dtype=torch.float32, device=DEVICE)
    Yt = torch.tensor(Y_tr if Y_tr.ndim == 2 else Y_tr[:, None], dtype=torch.float32, device=DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.MSELoss()
    n = len(Xt)
    for _ in range(epochs):
        perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(Xt[idx]), Yt[idx])
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def compute_jacobians_gpu(model: nn.Module, X: np.ndarray) -> np.ndarray:
    """Compute exact Jacobian J_f(x) of shape (n, m, d) on GPU cleanly."""
    model.eval()
    Xt = torch.tensor(X, dtype=torch.float32, device=DEVICE, requires_grad=True)
    Y = model(Xt)
    n, m = Y.shape
    d = Xt.shape[1]
    J = np.zeros((n, m, d), dtype=np.float32)
    for j in range(m):
        grad_j = torch.autograd.grad(Y[:, j].sum(), Xt, retain_graph=(j < m - 1))[0]
        J[:, j, :] = grad_j.detach().cpu().numpy()
    return J


# ===========================================================================
# V4a-1: 20-Seed Fixed-Rank Tangent-Plane Collapse (Theorem 7)
# ===========================================================================
def run_v4a1_collapse_20seed() -> pd.DataFrame:
    t0 = time.perf_counter()
    print("\n=== V4a-1: 20-Seed Fixed-Rank Tangent-Plane Collapse (Thm. 7, GPU) ===", flush=True)
    rows = []
    d = 32
    r = 8
    n_seeds = 20
    ms = [1, 2, 4, 8, 16]

    for m in ms:
        for seed in range(n_seeds):
            rng = np.random.default_rng(1000 + 100 * m + seed)
            torch.manual_seed(1000 + 100 * m + seed)
            # Fixed active rank r=8 subspace P (d, r)
            Q, _ = np.linalg.qr(rng.normal(size=(d, r)))
            W_out = rng.normal(scale=1.0 / np.sqrt(r), size=(r, m))
            W_quad = rng.normal(scale=0.35 / np.sqrt(r), size=(r, m))

            def target_fn(X):
                U = X @ Q  # (n, r)
                return np.sin(U) @ W_out + (U ** 2) @ W_quad

            X_tr = rng.normal(scale=1.0, size=(1200, d))
            Y_tr = target_fn(X_tr)
            X_ref = rng.normal(scale=1.0, size=(200, d))
            X_shift = rng.normal(loc=0.0, scale=2.2, size=(200, d))  # radial scale shift sigma=2.2

            model = SmoothMLP(d, m, hidden=128, depth=2)
            train_torch_reg(model, X_tr, Y_tr, epochs=140, lr=3e-3, batch=256)

            with torch.no_grad():
                F_ref = model(torch.tensor(X_ref, dtype=torch.float32, device=DEVICE)).cpu().numpy()
                F_sh = model(torch.tensor(X_shift, dtype=torch.float32, device=DEVICE)).cpu().numpy()
            J_ref = compute_jacobians_gpu(model, X_ref)     # (n, m, d)
            J_sh = compute_jacobians_gpu(model, X_shift)    # (n, m, d)

            # Secant pushforward cost ||f(x) - f(x')||
            C_sec = np.linalg.norm(F_ref[:, None, :] - F_sh[None, :, :], axis=2)
            w_sec = emd_cost(C_sec)

            # Forward local linearization cost ||J_f(x_i)(x'_j - x_i)||
            diff = X_shift[None, :, :] - X_ref[:, None, :]  # (n_r, n_s, d)
            # J_ref: (n_r, m, d) -> prod: (n_r, n_s, m)
            lin_fwd = np.einsum("imd,ijd->ijm", J_ref, diff)
            C_fwd = np.linalg.norm(lin_fwd, axis=2)
            w_fwd = emd_cost(C_fwd)

            # Reverse local linearization cost ||J_f(x'_j)(x_i - x'_j)||
            lin_rev = np.einsum("jmd,ijd->ijm", J_sh, -diff)
            C_rev = np.linalg.norm(lin_rev, axis=2)
            w_rev = emd_cost(C_rev)

            rows.append(dict(
                m=m, d=d, r=r, seed=seed,
                w_sec=w_sec, w_fwd=w_fwd, w_rev=w_rev,
                collapse_ratio=w_fwd / max(w_sec, 1e-12),
                asym_ratio=w_rev / max(w_fwd, 1e-12),
            ))
        sub = pd.DataFrame([x for x in rows if x["m"] == m])
        mn, lo, hi = bootstrap_ci(sub["collapse_ratio"].values)
        print(f"  [m={m:2d}] collapse W_fwd/W_sec = {mn:.4f} [95% CI {lo:.4f}, {hi:.4f}] | W_rev/W_fwd = {sub['asym_ratio'].mean():.2f}x", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v4a_collapse_20seed.csv"), index=False)
    print(f"  [V4a-1 done in {time.perf_counter() - t0:.1f}s]", flush=True)
    return df


# ===========================================================================
# V4a-2: 20-Seed Ambient-Dimension Scaling (Theorem 9, d=4..128)
# ===========================================================================
def run_v4a2_dim_scaling_20seed() -> pd.DataFrame:
    t0 = time.perf_counter()
    print("\n=== V4a-2: 20-Seed Ambient-Dimension Scaling d=4..128 (Thm. 9, GPU) ===", flush=True)
    rows = []
    r = 4
    n_seeds = 20
    alpha, lam = 1.0, 0.05

    for d in [4, 8, 16, 32, 64, 128]:
        for seed in range(n_seeds):
            rng = np.random.default_rng(2000 + 100 * d + seed)
            torch.manual_seed(2000 + 100 * d + seed)
            Q, _ = np.linalg.qr(rng.normal(size=(d, r)))

            def psi(X):
                U = X @ Q
                return (np.sin(U[:, 0]) * np.cos(U[:, 1]) + 0.5 * np.sin(2.0 * U[:, 2]) - 0.3 * np.tanh(U[:, 3]))

            X_tr = rng.normal(scale=1.0, size=(1500, d))
            y_tr = psi(X_tr)
            X_ref = rng.normal(scale=1.0, size=(300, d))
            y_ref = psi(X_ref)

            model = SmoothMLP(d, 1, hidden=128, depth=2)
            train_torch_reg(model, X_tr, y_tr, epochs=130, lr=3e-3, batch=256)

            with torch.no_grad():
                F_ref = model(torch.tensor(X_ref, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()
            S_ref = np.zeros_like(F_ref)  # zero baseline fallback

            # Active subspace basis V_act strictly from D_ref!
            J_ref = compute_jacobians_gpu(model, X_ref)
            V_act, _ = active_subspace_basis(J_ref, energy=0.98)
            L_iso = estimate_lipschitz_ref(X_ref, y_ref, mode="knn_quantile", q=0.98, k=10, inflate=1.15)
            L_act = estimate_lipschitz_ref(X_ref @ V_act, y_ref, mode="knn_quantile", q=0.98, k=10, inflate=1.15)

            # Evaluate 2 shifts: (1) Covariate OOD (scale 2.2x), (2) Target-side sign flip
            for sname, X_te, y_te in [
                ("CovShift-2.2x", rng.normal(scale=2.2, size=(400, d)), None),
                ("TargetSwitch-Flip", rng.normal(scale=1.0, size=(400, d)), "flip"),
            ]:
                if y_te is None:
                    y_te_arr = psi(X_te)
                else:
                    y_te_arr = -psi(X_te)
                with torch.no_grad():
                    F_te = model(torch.tensor(X_te, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()
                S_te = np.zeros_like(F_te)

                # Evaluate Isotropic KMC vs Active-Subspace Audited-KMC & Auto-Audited-KMC
                res_act = eval_all_gates(F_ref, S_ref, X_ref, y_ref, F_te, S_te, X_te, y_te_arr,
                                         alpha=alpha, lam=lam, L_y=L_act, V=V_act, seed=seed)
                # Also get isotropic KMC-3Way explicitly
                e_te = np.abs(F_te - y_te_arr); e_s_te = np.abs(S_te - y_te_arr)
                g_iso, chk_iso, _, _, _ = gate_kmc_3way(F_te, S_te, X_te, X_ref, y_ref, L_y=L_iso, alpha=alpha, lam=lam, check_pass=(e_te <= e_s_te))
                d_iso = net_advantage(e_te, e_s_te, g_iso, chk_iso, alpha, lam)
                res_act["KMC-Isotropic"] = dict(delta=d_iso, gc=governance_capture(d_iso, res_act["AlwaysOn"]["delta"], res_act["Oracle"]["delta"]),
                                                check_rate=float(np.mean(chk_iso)))
                for mname, vals in res_act.items():
                    rows.append(dict(d=d, r_est=V_act.shape[1], shift=sname, seed=seed, method=mname, **vals))

        sub = pd.DataFrame([x for x in rows if x["d"] == d])
        iso_c = sub[(sub["shift"] == "CovShift-2.2x") & (sub["method"] == "KMC-Isotropic")]["delta"].mean()
        act_c = sub[(sub["shift"] == "CovShift-2.2x") & (sub["method"] == "Auto-Audited-KMC")]["delta"].mean()
        w1_t = sub[(sub["shift"] == "TargetSwitch-Flip") & (sub["method"] == "Unsupervised-W1")]["delta"].mean()
        aut_t = sub[(sub["shift"] == "TargetSwitch-Flip") & (sub["method"] == "Auto-Audited-KMC")]["delta"].mean()
        print(f"  [d={d:3d}] CovShift: KMC-Iso={iso_c:+.4f} vs Auto-Act={act_c:+.4f} | TargetFlip: W1={w1_t:+.4f} vs Auto-Act={aut_t:+.4f}", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v4a_dim_scaling_20seed.csv"), index=False)
    print(f"  [V4a-2 done in {time.perf_counter() - t0:.1f}s]", flush=True)
    return df


# ===========================================================================
# V4b: 20-Seed Real 2D CNN on UCI Digits (Covariate + Target Label Swap)
# ===========================================================================
def run_v4b_cnn_digits_20seed() -> pd.DataFrame:
    t0 = time.perf_counter()
    print("\n=== V4b: 20-Seed Real 2D CNN on UCI Digits (GPU) ===", flush=True)
    digits = load_digits()
    X_img = digits.images.astype(np.float32) / 16.0  # (1797, 8, 8)
    y_all = digits.target.astype(int)
    n_total = len(y_all)
    n_seeds = 20
    alpha, lam = 2.0, 0.03
    rows = []

    def make_onehot(y):
        oh = np.zeros((len(y), 10), dtype=np.float32)
        oh[np.arange(len(y)), y] = 1.0
        return oh

    def rot_imgs(imgs, angle):
        return np.stack([nd_rotate(im, angle, reshape=False, order=1, mode="nearest") for im in imgs]).astype(np.float32)

    for seed in range(n_seeds):
        rng = np.random.default_rng(3000 + seed)
        torch.manual_seed(3000 + seed)
        perm = rng.permutation(n_total)
        idx_tr = perm[:950]
        idx_ref = perm[950:1250]
        idx_te = perm[1250:]

        # Specialist: 2D CNN trained strictly on clean digits (high accuracy ~98.5% clean, brittle under rotation!)
        cnn = DigitsCNN().to(DEVICE)
        Xt = torch.tensor(X_img[idx_tr, None, :, :], device=DEVICE)
        yt = torch.tensor(y_all[idx_tr], dtype=torch.long, device=DEVICE)
        opt = torch.optim.AdamW(cnn.parameters(), lr=2.5e-3, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        for ep in range(45):
            p = torch.randperm(len(Xt), device=DEVICE)
            for i in range(0, len(Xt), 128):
                b = p[i:i + 128]
                opt.zero_grad(set_to_none=True)
                ce(cnn(Xt[b]), yt[b]).backward()
                opt.step()
        cnn.eval()

        # Generalist: rotation + noise augmented LogisticRegression on flattened pixels (lower clean acc ~85%, more shift-robust!)
        X_aug_list = [X_img[idx_tr].reshape(-1, 64)]
        y_aug_list = [y_all[idx_tr]]
        for ang in [-60, -30, 30, 60, 90]:
            X_aug_list.append(rot_imgs(X_img[idx_tr], ang).reshape(-1, 64))
            y_aug_list.append(y_all[idx_tr])
        X_aug_list.append(np.clip(X_img[idx_tr] + rng.normal(0, 0.35, size=X_img[idx_tr].shape), 0, 1).reshape(-1, 64))
        y_aug_list.append(y_all[idx_tr])
        gen = LogisticRegression(C=0.25, max_iter=300)
        gen.fit(np.vstack(X_aug_list), np.concatenate(y_aug_list))

        def pred_cnn(imgs):
            with torch.no_grad():
                logits = cnn(torch.tensor(imgs[:, None, :, :], dtype=torch.float32, device=DEVICE))
                return torch.softmax(logits, dim=1).cpu().numpy()

        F_ref = pred_cnn(X_img[idx_ref])
        S_ref = gen.predict_proba(X_img[idx_ref].reshape(-1, 64))
        Y_ref = make_onehot(y_all[idx_ref])
        X_ref_flat = X_img[idx_ref].reshape(-1, 64)
        L_ref = estimate_lipschitz_ref(X_ref_flat, Y_ref, mode="knn_quantile", q=0.95, k=8, inflate=1.1)

        shifts = [
            ("Clean", X_img[idx_te], y_all[idx_te]),
            ("Rot-30", rot_imgs(X_img[idx_te], 30.0), y_all[idx_te]),
            ("Rot-60", rot_imgs(X_img[idx_te], 60.0), y_all[idx_te]),
            ("Rot-90", rot_imgs(X_img[idx_te], 90.0), y_all[idx_te]),
            ("Noise-0.4", np.clip(X_img[idx_te] + rng.normal(0, 0.4, size=X_img[idx_te].shape), 0, 1).astype(np.float32), y_all[idx_te]),
            ("Noise-0.8", np.clip(X_img[idx_te] + rng.normal(0, 0.8, size=X_img[idx_te].shape), 0, 1).astype(np.float32), y_all[idx_te]),
            ("LabelSwap-50%", X_img[idx_te], np.where(rng.random(len(idx_te)) < 0.5, (y_all[idx_te] + 1) % 10, y_all[idx_te])),
            ("LabelSwap-100%", X_img[idx_te], (y_all[idx_te] + 1) % 10),
        ]
        for sname, imgs_t, y_t in shifts:
            F_te = pred_cnn(imgs_t)
            S_te = gen.predict_proba(imgs_t.reshape(-1, 64))
            Y_te = make_onehot(y_t)
            acc_cnn = float(np.mean(np.argmax(F_te, axis=1) == y_t))
            acc_gen = float(np.mean(np.argmax(S_te, axis=1) == y_t))
            res = eval_all_gates(F_ref, S_ref, X_ref_flat, Y_ref, F_te, S_te, imgs_t.reshape(-1, 64), Y_te,
                                 alpha=alpha, lam=lam, L_y=L_ref, seed=seed, is_prob=True)
            for mname, vals in res.items():
                rows.append(dict(shift=sname, seed=seed, method=mname, acc_cnn=acc_cnn, acc_gen=acc_gen, **vals))

        if (seed + 1) % 5 == 0:
            print(f"  [V4b CNN Digits] completed seed {seed+1}/{n_seeds} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v4b_cnn_digits_20seed.csv"), index=False)
    print(f"  [V4b done in {time.perf_counter() - t0:.1f}s]", flush=True)
    return df


# ===========================================================================
# V4c: 20-Seed Large-Scale Real California Housing (20,640) + Diabetes + Cancer
#      + L_hat Miscalibration Sensitivity Sweep
# ===========================================================================
def run_v4c_real_tabular_20seed() -> tuple[pd.DataFrame, pd.DataFrame]:
    t0 = time.perf_counter()
    print("\n=== V4c: 20-Seed Real California Housing (20,640) + Diabetes + Breast Cancer (GPU) ===", flush=True)
    cal = fetch_california_housing()
    X_cal_raw = cal.data.astype(np.float64)
    y_cal = cal.target.astype(np.float64)
    lat = X_cal_raw[:, 6]
    medinc = X_cal_raw[:, 0]

    rows = []
    ly_rows = []
    n_seeds = 20
    alpha, lam = 1.0, 0.03

    # Indices for California Housing geographic bands
    idx_socal = np.where(lat <= 34.5)[0]
    idx_central = np.where((lat > 34.5) & (lat <= 36.5))[0]
    idx_bay = np.where((lat > 36.5) & (lat <= 38.0))[0]
    idx_north = np.where(lat > 38.0)[0]
    idx_rich = np.where(medinc > 6.5)[0]

    for seed in range(n_seeds):
        rng = np.random.default_rng(4000 + seed)
        torch.manual_seed(4000 + seed)

        p_sc = rng.permutation(idx_socal)
        tr_i = p_sc[:4500]
        ref_i = p_sc[4500:5200]
        te_sc = p_sc[5200:6000]

        scaler = StandardScaler().fit(X_cal_raw[tr_i])
        X_tr = scaler.transform(X_cal_raw[tr_i])
        X_ref = scaler.transform(X_cal_raw[ref_i])
        y_tr = y_cal[tr_i]
        y_ref = y_cal[ref_i]

        # Specialist: Deep Residual MLP trained strictly on Southern California!
        spec = ResMLP(8, 1, hidden=128)
        train_torch_reg(spec, X_tr, y_tr, epochs=90, lr=2.5e-3, wd=1e-4, batch=256)

        # Generalist: Global state-wide Ridge linear model (worse in SoCal, stable across California!)
        idx_glob = rng.choice(len(y_cal), 2000, replace=False)
        gen = Ridge(alpha=10.0).fit(scaler.transform(X_cal_raw[idx_glob]), y_cal[idx_glob])

        def pred_spec(X_s):
            with torch.no_grad():
                return spec(torch.tensor(X_s, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()

        F_ref = pred_spec(X_ref)
        S_ref = gen.predict(X_ref)
        L_ref = estimate_lipschitz_ref(X_ref, y_ref, mode="knn_quantile", q=0.95, k=10, inflate=1.1)
        sig_ref = estimate_noise_sigma_ref(X_ref, y_ref, k=6)

        cal_shifts = [
            ("Cal-SoCal-InDist", te_sc, False),
            ("Cal-CentralCoast", rng.choice(idx_central, min(800, len(idx_central)), replace=False), False),
            ("Cal-BayArea", rng.choice(idx_bay, min(800, len(idx_bay)), replace=False), False),
            ("Cal-FarNorth", rng.choice(idx_north, min(800, len(idx_north)), replace=False), False),
            ("Cal-HighIncome", rng.choice(idx_rich, min(800, len(idx_rich)), replace=False), False),
            ("Cal-BubbleCrash-Target", te_sc, True),
        ]
        for sname, idx_t, is_bubble in cal_shifts:
            X_te = scaler.transform(X_cal_raw[idx_t])
            y_te = y_cal[idx_t].copy()
            if is_bubble:
                # Target-side structural market shock: specialist trained on pre-crash fails on same SoCal homes!
                y_te = 1.6 + 0.35 * (y_te - 2.0) - 0.8 * np.tanh(y_te - 2.5)
                # Generalist re-indexed to post-crash macro mean
                S_te = np.full_like(y_te, float(np.mean(y_te)))
            else:
                S_te = gen.predict(X_te)
            F_te = pred_spec(X_te)
            res = eval_all_gates(F_ref, S_ref, X_ref, y_ref, F_te, S_te, X_te, y_te,
                                 alpha=alpha, lam=lam, L_y=L_ref, sigma=sig_ref, seed=seed)
            for mname, vals in res.items():
                rows.append(dict(dataset="CaliforniaHousing", shift=sname, seed=seed, method=mname, **vals))

            # L_hat misspecification sensitivity sweep on Cal-BayArea and Cal-BubbleCrash
            if sname in ("Cal-BayArea", "Cal-BubbleCrash-Target"):
                e_te = np.abs(F_te - y_te); e_s_te = np.abs(S_te - y_te)
                for mult in [0.5, 0.75, 1.0, 1.25, 1.5, 2.0]:
                    res_m = eval_all_gates(F_ref, S_ref, X_ref, y_ref, F_te, S_te, X_te, y_te,
                                           alpha=alpha, lam=lam, L_y=L_ref * mult, sigma=sig_ref, seed=seed)
                    for mname in ["KMC-3Way", "Audited-KMC-3Way", "Auto-Audited-KMC"]:
                        ly_rows.append(dict(shift=sname, seed=seed, ly_mult=mult, method=mname, **res_m[mname]))

        # Also 20-seed Diabetes (BMI split) & Breast Cancer (mean radius split)
        diab = load_diabetes()
        Xd, yd = diab.data, (diab.target - diab.target.mean()) / diab.target.std()
        bmi = Xd[:, 2]
        low_b = np.where(bmi <= np.median(bmi))[0]
        hi_b = np.where(bmi > np.median(bmi))[0]
        p_lb = rng.permutation(low_b)
        sc_d = StandardScaler().fit(Xd[p_lb[:150]])
        Xd_tr, yd_tr = sc_d.transform(Xd[p_lb[:150]]), yd[p_lb[:150]]
        Xd_ref, yd_ref = sc_d.transform(Xd[p_lb[150:]]), yd[p_lb[150:]]
        spec_d = SmoothMLP(10, 1, hidden=64, depth=2)
        train_torch_reg(spec_d, Xd_tr, yd_tr, epochs=120, lr=3e-3, wd=1e-3, batch=64)
        gen_d = Ridge(alpha=5.0).fit(sc_d.transform(Xd), yd)
        with torch.no_grad():
            Fd_ref = spec_d(torch.tensor(Xd_ref, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()
        Sd_ref = gen_d.predict(Xd_ref)
        Ld_ref = estimate_lipschitz_ref(Xd_ref, yd_ref, mode="knn_quantile", q=0.95, k=8, inflate=1.1)
        for sname, idx_t, flip in [("Diab-HighBMI", hi_b, False), ("Diab-TargetFlip", hi_b, True)]:
            Xt_d = sc_d.transform(Xd[idx_t])
            yt_d = -yd[idx_t] if flip else yd[idx_t]
            with torch.no_grad():
                Ft_d = spec_d(torch.tensor(Xt_d, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()
            St_d = np.zeros_like(yt_d) if flip else gen_d.predict(Xt_d)
            res_d = eval_all_gates(Fd_ref, Sd_ref, Xd_ref, yd_ref, Ft_d, St_d, Xt_d, yt_d,
                                   alpha=1.0, lam=0.03, L_y=Ld_ref, seed=seed)
            for mname, vals in res_d.items():
                rows.append(dict(dataset="Diabetes", shift=sname, seed=seed, method=mname, **vals))

        # Breast Cancer (30 features, split by median tumor radius -> malignant/large OOD!)
        bc = load_breast_cancer()
        Xb, yb = bc.data, bc.target.astype(float)
        rad = Xb[:, 0]
        small_r = np.where(rad <= np.quantile(rad, 0.55))[0]
        large_r = np.where(rad > np.quantile(rad, 0.55))[0]
        p_sr = rng.permutation(small_r)
        sc_b = StandardScaler().fit(Xb[p_sr[:210]])
        Xb_tr, yb_tr = sc_b.transform(Xb[p_sr[:210]]), yb[p_sr[:210]]
        Xb_ref, yb_ref = sc_b.transform(Xb[p_sr[210:]]), yb[p_sr[210:]]
        spec_b = SmoothMLP(30, 1, hidden=64, depth=2)
        train_torch_reg(spec_b, Xb_tr, yb_tr, epochs=110, lr=2.5e-3, wd=1e-3, batch=64)
        gen_b = Ridge(alpha=15.0).fit(sc_b.transform(Xb), yb)
        with torch.no_grad():
            Fb_ref = np.clip(spec_b(torch.tensor(Xb_ref, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel(), 0, 1)
        Sb_ref = np.clip(gen_b.predict(Xb_ref), 0, 1)
        Lb_ref = estimate_lipschitz_ref(Xb_ref, yb_ref, mode="knn_quantile", q=0.95, k=8, inflate=1.1)
        for sname, idx_t, flip in [("Cancer-LargeTumor", large_r, False), ("Cancer-LabelFlip", large_r, True)]:
            Xt_b = sc_b.transform(Xb[idx_t])
            yt_b = (1.0 - yb[idx_t]) if flip else yb[idx_t]
            with torch.no_grad():
                Ft_b = np.clip(spec_b(torch.tensor(Xt_b, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel(), 0, 1)
            St_b = np.full_like(yt_b, 0.5) if flip else np.clip(gen_b.predict(Xt_b), 0, 1)
            res_b = eval_all_gates(Fb_ref, Sb_ref, Xb_ref, yb_ref, Ft_b, St_b, Xt_b, yt_b,
                                   alpha=1.5, lam=0.03, L_y=Lb_ref, seed=seed)
            for mname, vals in res_b.items():
                rows.append(dict(dataset="BreastCancer", shift=sname, seed=seed, method=mname, **vals))

        if (seed + 1) % 5 == 0:
            print(f"  [V4c Real Tabular] completed seed {seed+1}/{n_seeds} ({time.perf_counter()-t0:.1f}s)", flush=True)

    df_tab = pd.DataFrame(rows)
    df_ly = pd.DataFrame(ly_rows)
    df_tab.to_csv(os.path.join(OUT, "v4c_real_tabular_20seed.csv"), index=False)
    df_ly.to_csv(os.path.join(OUT, "v4c_ly_sensitivity_20seed.csv"), index=False)
    print(f"  [V4c done in {time.perf_counter() - t0:.1f}s]", flush=True)
    return df_tab, df_ly


def build_stats_summary(df_col, df_dim, df_cnn, df_tab) -> dict:
    summary = {}
    # 1. Collapse stats
    col_stats = {}
    for m, grp in df_col.groupby("m"):
        mn, lo, hi = bootstrap_ci(grp["collapse_ratio"].values)
        p_lt = paired_wilcoxon_p(grp["w_sec"].values, grp["w_fwd"].values, alt="greater")
        p_rev = paired_wilcoxon_p(grp["w_rev"].values, grp["w_fwd"].values, alt="greater")
        col_stats[int(m)] = dict(collapse_mean=round(mn, 4), ci95=[round(lo, 4), round(hi, 4)],
                                 p_sec_gt_fwd=p_lt, p_rev_gt_fwd=p_rev, asym_mean=round(float(grp["asym_ratio"].mean()), 2))
    summary["v4a1_collapse"] = col_stats

    # 2. CNN Digits paired stats (Auto-Audited-KMC vs Unsupervised-W1 and vs AlwaysOn)
    cnn_stats = {}
    for sh, grp in df_cnn.groupby("shift"):
        piv = grp.pivot(index="seed", columns="method", values="delta")
        rec = {}
        for m in ["AlwaysOn", "Oracle", "Unsupervised-W1", "KMC-3Way", "Ville-SeqAudit", "Audited-KMC-3Way", "Auto-Audited-KMC"]:
            mn, lo, hi = bootstrap_ci(piv[m].values)
            rec[m] = dict(mean=round(mn, 4), ci95=[round(lo, 4), round(hi, 4)])
        rec["p_Auto_gt_W1"] = paired_wilcoxon_p(piv["Auto-Audited-KMC"].values, piv["Unsupervised-W1"].values, alt="greater")
        rec["p_Auto_gt_AlwaysOn"] = paired_wilcoxon_p(piv["Auto-Audited-KMC"].values, piv["AlwaysOn"].values, alt="greater")
        cnn_stats[sh] = rec
    summary["v4b_cnn_digits"] = cnn_stats

    # 3. Real Tabular paired stats
    tab_stats = {}
    for sh, grp in df_tab.groupby("shift"):
        piv = grp.pivot(index="seed", columns="method", values="delta")
        rec = {}
        for m in ["AlwaysOn", "Oracle", "Unsupervised-W1", "KMC-3Way", "Ville-SeqAudit", "Audited-KMC-3Way", "Auto-Audited-KMC"]:
            mn, lo, hi = bootstrap_ci(piv[m].values)
            rec[m] = dict(mean=round(mn, 4), ci95=[round(lo, 4), round(hi, 4)])
        rec["p_Auto_gt_W1"] = paired_wilcoxon_p(piv["Auto-Audited-KMC"].values, piv["Unsupervised-W1"].values, alt="greater")
        rec["p_Auto_gt_AlwaysOn"] = paired_wilcoxon_p(piv["Auto-Audited-KMC"].values, piv["AlwaysOn"].values, alt="greater")
        tab_stats[sh] = rec
    summary["v4c_real_tabular"] = tab_stats
    return summary


def main():
    t0 = time.perf_counter()
    print(f"Suite V4 running on DEVICE={DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)
    df_col = run_v4a1_collapse_20seed()
    df_dim = run_v4a2_dim_scaling_20seed()
    df_cnn = run_v4b_cnn_digits_20seed()
    df_tab, df_ly = run_v4c_real_tabular_20seed()

    summary = build_stats_summary(df_col, df_dim, df_cnn, df_tab)
    summary["total_time_s"] = round(time.perf_counter() - t0, 1)
    with open(os.path.join(OUT, "v4_summary_and_stats.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"\n=== SUITE V4 COMPLETE in {summary['total_time_s']}s ===", flush=True)


if __name__ == "__main__":
    main()
