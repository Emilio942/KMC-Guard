"""Decisive Empirical Test of Theorem 7 (Active Tangent-Plane Collapse + Saturation Collapse).

Fixes input dimension d = 16 and ACTIVE SUBSPACE RANK r = 8 (so the target depends on all 8
active coordinates u = A x in R^8, regardless of output dim m!), and sweeps output dimension
m in {1, 2, 4, 8} so the active tangent-plane codimension is (r - m) in {7, 6, 4, 0}.

Tests:
  - Smooth analytic radial baseline: f(x) = ||A x||^2  (m=1, r=8)
  - Trained MLPs with ReLU, Tanh, GELU, SiLU activations across m in {1, 2, 4, 8} (3 seeds each)
  - Scale shift sigma = 1.6 (extrapolation)
Measures: W_sec, W_loc_fwd, W_loc_rev, collapse_ratio = W_loc_fwd / W_sec,
          asymmetry = W_loc_rev / W_loc_fwd, corr(c_loc_fwd, c_sec), pointwise median ratio.

Outputs: results/phase2_neural/n2a_active_collapse.csv
"""
from __future__ import annotations

import os, sys, time
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.gates import w1_nd, w1_cost, cost_local, cost_secant
from src.exp_neural_v2 import DEV, OUT, make_A, build_mlp, train_mlp, predict_np, jacobian_np


def target_rank_r(X: np.ndarray, A: np.ndarray, m: int, rng_w: np.random.Generator) -> np.ndarray:
    """Smooth nonlinear target depending on ALL r=8 coordinates of u = A x, outputting m dims.
    Uses quadratic + trigonometric nonlinearities so J_f(x) rotates richly across the r-D subspace!
    """
    U = X @ A.T  # (n, r)
    r = U.shape[1]
    # Mix all r active dims into each of the m outputs via orthonormal/random weights
    W1 = rng_w.standard_normal((r, m)) / np.sqrt(r)
    W2 = rng_w.standard_normal((r, m)) / np.sqrt(r)
    Z1 = U @ W1
    Z2 = U @ W2
    # Nonlinear combination ensuring every output depends on multiple active coordinates with curvature
    # (For m=1: sin(z1)*cos(z2) + 0.3*sum(u_k^2)/r; generalizes cleanly to any m!)
    rad_mix = np.zeros((len(X), m))
    for j in range(m):
        # Different weighted quadratic form in all r active coords for each output j
        q_w = rng_w.uniform(0.5, 1.5, size=r)
        rad_mix[:, j] = 0.25 * ((U ** 2) @ q_w) / np.sqrt(r)
    return np.sin(1.3 * Z1) * np.cos(1.3 * Z2) + rad_mix


def main(n_seeds: int = 3):
    t0 = time.time()
    d = 16
    r = 8
    sigma = 1.6
    n_ot = 400
    m_list = [1, 2, 4, 8]
    acts = [
        ("ReLU", torch.nn.ReLU),
        ("Tanh", torch.nn.Tanh),
        ("GELU", torch.nn.GELU),
        ("SiLU", torch.nn.SiLU),
    ]
    rows = []

    # 1. Exact analytic smooth radial benchmark: f(x) = ||A x||^2 / sqrt(r), r=8, m=1
    for seed in range(n_seeds):
        rng = np.random.default_rng(700 + seed)
        A = make_A(d, r, rng)
        Xa = rng.standard_normal((n_ot, d))
        Xb = sigma * rng.standard_normal((n_ot, d))
        Ua, Ub = Xa @ A.T, Xb @ A.T
        Fa = (np.sum(Ua ** 2, axis=1, keepdims=True)) / np.sqrt(r)
        Fb = (np.sum(Ub ** 2, axis=1, keepdims=True)) / np.sqrt(r)
        Ja = (2.0 * Ua @ A / np.sqrt(r))[:, None, :]
        Jb = (2.0 * Ub @ A / np.sqrt(r))[:, None, :]
        C_sec = cost_secant(Fa, Fb)
        C_fwd = cost_local(Ja, Xa, Xb)
        C_rev = cost_local(Jb, Xb, Xa)
        w_sec, w_fwd, w_rev = w1_cost(C_sec), w1_cost(C_fwd), w1_cost(C_rev)
        rows.append(dict(
            d=d, r=r, m=1, active_codim=r - 1, act="Analytic-Quad", seed=seed,
            train_mse=0.0, w_sec=w_sec, w_loc_fwd=w_fwd, w_loc_rev=w_rev,
            collapse_fwd=w_fwd / w_sec, collapse_rev=w_rev / w_sec,
            asym_rev_over_fwd=w_rev / max(w_fwd, 1e-12),
            corr_fwd_sec=float(np.corrcoef(C_fwd.ravel(), C_sec.ravel())[0, 1]),
            pt_med_ratio=float(np.median(C_fwd.ravel() / np.maximum(C_sec.ravel(), 1e-12))),
        ))

    # 2. Trained neural networks with fixed active rank r = 8 and varying m in {1, 2, 4, 8}
    for m in m_list:
        for act_name, act_cls in acts:
            for seed in range(n_seeds):
                rng = np.random.default_rng(10000 * m + 100 * seed + hash(act_name) % 89)
                A = make_A(d, r, rng)
                # Fix target weights cleanly via deterministic generator
                w_seed = 5000 * m + seed
                def y_fn(X):
                    return target_rank_r(X, A, m, np.random.default_rng(w_seed))

                Xtr = rng.standard_normal((16000, d))
                Ytr = y_fn(Xtr)
                model = build_mlp(d, [160, 160], m, act_cls).to(DEV)
                train_mlp(model, Xtr, Ytr, epochs=1200, lr=2e-3, bs=512, seed=seed)
                mse = float(np.mean((predict_np(model, Xtr[:2000]) - Ytr[:2000]) ** 2))

                Xa = rng.standard_normal((n_ot, d))
                Xb = sigma * rng.standard_normal((n_ot, d))
                Fa, Fb = predict_np(model, Xa), predict_np(model, Xb)
                Ja = jacobian_np(model, Xa, m)
                Jb = jacobian_np(model, Xb, m)

                C_sec = cost_secant(Fa, Fb)
                C_fwd = cost_local(Ja, Xa, Xb)
                C_rev = cost_local(Jb, Xb, Xa)
                w_sec, w_fwd, w_rev = w1_cost(C_sec), w1_cost(C_fwd), w1_cost(C_rev)

                rows.append(dict(
                    d=d, r=r, m=m, active_codim=r - m, act=act_name, seed=seed,
                    train_mse=mse, w_sec=w_sec, w_loc_fwd=w_fwd, w_loc_rev=w_rev,
                    collapse_fwd=w_fwd / max(w_sec, 1e-12),
                    collapse_rev=w_rev / max(w_sec, 1e-12),
                    asym_rev_over_fwd=w_rev / max(w_fwd, 1e-12),
                    corr_fwd_sec=float(np.corrcoef(C_fwd.ravel(), C_sec.ravel())[0, 1]),
                    pt_med_ratio=float(np.median(C_fwd.ravel() / np.maximum(C_sec.ravel(), 1e-12))),
                ))
        print(f"[N2a-fixed r=8] m={m} done ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "n2a_active_collapse.csv"), index=False)
    print("\n=== N2a (FIXED ACTIVE RANK r=8, d=16): COLLAPSE RATIO W_loc_fwd / W_sec ===")
    print(df.pivot_table(index=["m", "active_codim"], columns="act", values="collapse_fwd").round(4).to_string())
    print("\n=== N2a (r=8): REVERSE COLLAPSE W_loc_rev / W_sec ===")
    print(df.pivot_table(index=["m", "active_codim"], columns="act", values="collapse_rev").round(4).to_string())
    print("\n=== N2a (r=8): POINTWISE CORRELATION corr(c_loc_fwd, c_sec) ===")
    print(df.pivot_table(index=["m", "active_codim"], columns="act", values="corr_fwd_sec").round(4).to_string())
    print("\n=== N2a (r=8): POINTWISE MEDIAN RATIO c_loc_fwd / c_sec ===")
    print(df.pivot_table(index=["m", "active_codim"], columns="act", values="pt_med_ratio").round(3).to_string())


if __name__ == "__main__":
    main(n_seeds=3)
