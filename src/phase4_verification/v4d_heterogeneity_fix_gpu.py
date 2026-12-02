"""Phase 4 — Suite V4d: Fixing the Heterogeneous-Shift Blind Spot Discovered in Suite V4!

In Suite V4b/V4c, 20-seed verification exposed a genuine limitation of Phase 2's Auto-Audited-KMC:
  - When p_loo > 0.35 (packing barrier in d >= 8), Auto-Audited-KMC routed unconditionally to
    stream-level Ville-SeqAudit (all-or-nothing decision).
  - That protected homogeneous failures (Cal-FarNorth: -0.0005 vs -0.0195), BUT threw away
    ~70% of per-sample Oracle capture on HETEROGENEOUS real shifts (Cal-HighIncome: +0.030 vs
    +0.103 for Audited-KMC-3Way; CNN Digits Rot-30: +0.041 vs +0.126!).

Suite V4d tests a strictly zero-leakage upgrade: **Auto-Audited-KMC v2 (Heterogeneity-Aware)**:
  1. Spend the SAME m_probe = 20 probe queries (already budgeted for Active Prior Falsification).
  2. From those m_probe observed advantages Z_t = u(e_t) - u(e_{s,t}) ALONE:
     - Compute empirical positive-advantage fraction p_pos = mean(Z_t > 0) and mean_hat = mean(Z_t).
     - Estimate the **heterogeneity value**: H_hat = mean(max(Z_t, 0)) - max(mean(Z_t), 0).
       Notice: H_hat is the exact sample estimate of the per-sample Oracle gap above the best
       fixed stream decision!
     - If H_hat > lam (heterogeneous regime — per-sample selectivity is worth paying > lam!) AND
       prior is NOT falsified: deploy per-sample Audited-KMC-3Way (reusing the m_probe labels
       as re-anchoring points!).
     - Otherwise (homogeneous regime OR target-side prior falsified): deploy Ville-SeqAudit
       (reusing the m_probe labels for free!).

Evaluates across 20 seeds on BOTH:
  - Real 2D CNN on UCI Digits (all 8 shifts)
  - Real Large-Scale California Housing 20,640 samples (all 6 shifts)
with exact 95% bootstrap CIs and paired Wilcoxon tests!

Output:
  results/phase4_verification/v4d_heterogeneity_v2_20seed.csv
  results/phase4_verification/v4d_heterogeneity_v2_summary.json
"""
from __future__ import annotations

import json, os, sys, time, warnings
warnings.filterwarnings("ignore")

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.ndimage import rotate as nd_rotate
from sklearn.datasets import load_digits, fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
OUT = os.path.join(ROOT, "results", "phase4_verification")
os.makedirs(OUT, exist_ok=True)

from src.kmc import (
    estimate_lipschitz_ref,
    estimate_noise_sigma_ref,
    gate_kmc_3way,
    gate_sequential_audit,
    gate_audited_kmc_3way,
    gate_auto_audited_kmc,
    _check_prior_violation,
)
from src.phase4_verification.v4_neural_and_real_gpu import (
    DEVICE, DigitsCNN, ResMLP, train_torch_reg,
    net_advantage, oracle_advantage, bootstrap_ci, paired_wilcoxon_p,
)

torch.set_num_threads(2)


def gate_auto_audited_kmc_v2(
    F, S, X, Y, e, e_s, X_ref, Y_ref, F_ref, S_ref,
    L_y: float, alpha: float, lam: float,
    check_pass: np.ndarray, m_probe: int = 20, sigma: float = 0.0,
    delta_audit: float = 0.02, seed: int = 0,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Heterogeneity-Aware Auto-Audited-KMC v2 (zero test peeking — uses ONLY m_probe labels!)."""
    n = len(X)
    m0 = min(n, m_probe)
    rng = np.random.default_rng(seed)
    probe_idx = rng.choice(n, m0, replace=False)

    # 1. Check active prior falsification on the m0 probed points
    viols = _check_prior_violation(X[probe_idx], Y[probe_idx], X_ref, Y_ref, L_y, sigma=sigma, tol_slack=0.05)
    viol_frac = float(np.mean(viols > 0.0))
    prior_falsified = (viol_frac > 0.15) or (not np.isfinite(L_y))

    # 2. Estimate empirical heterogeneity value H_hat = mean(max(Z,0)) - max(mean(Z), 0) from probe ONLY!
    z_probe = np.exp(-alpha * e[probe_idx]) - np.exp(-alpha * e_s[probe_idx])
    h_hat = float(np.mean(np.maximum(z_probe, 0.0)) - max(float(np.mean(z_probe)), 0.0))

    # Route: if prior holds AND heterogeneity value clearly exceeds check cost (H_hat > 1.25 * lam),
    # deploy per-sample re-anchored KMC-3Way; otherwise deploy dimension-free Ville-SeqAudit!
    if (not prior_falsified) and (h_hat > 1.25 * lam):
        # Re-anchor reference set with the m0 probed points and run KMC-3Way on remaining points!
        mask_rest = np.ones(n, dtype=bool)
        mask_rest[probe_idx] = False
        X_aug = np.vstack([X_ref, X[probe_idx]])
        Y_aug = np.concatenate([Y_ref, Y[probe_idx]], axis=0)
        g = np.zeros(n, dtype=bool)
        chk = np.zeros(n, dtype=bool)
        chk[probe_idx] = True
        g[probe_idx] = check_pass[probe_idx]
        if np.any(mask_rest):
            g_r, chk_r, _, _, _ = gate_kmc_3way(
                F[mask_rest], S[mask_rest], X[mask_rest], X_aug, Y_aug,
                L_y=L_y, alpha=alpha, lam=lam, check_pass=check_pass[mask_rest], sigma=sigma,
            )
            g[mask_rest] = g_r
            chk[mask_rest] = chk_r
        return g, chk, dict(mode="Hetero-KMC-3Way", h_hat=h_hat, viol_frac=viol_frac)
    else:
        g, chk, info = gate_sequential_audit(
            e, e_s, alpha=alpha, lam=lam, check_pass=check_pass,
            delta=delta_audit, m_min=10, m_max=min(120, n),
            seed=seed, pre_probed_idx=probe_idx,
        )
        info.update(mode="Homo/Falsified-SeqAudit", h_hat=h_hat, viol_frac=viol_frac)
        return g, chk, info


def main():
    t0 = time.perf_counter()
    print(f"=== SUITE V4d: Heterogeneity-Aware Auto-Audited-KMC v2 (20 seeds, {DEVICE}) ===", flush=True)
    rows = []

    # ------------------------------------------------------------------
    # Part 1: 20-Seed Real 2D CNN on UCI Digits
    # ------------------------------------------------------------------
    digits = load_digits()
    X_img = digits.images.astype(np.float32) / 16.0
    y_all = digits.target.astype(int)
    n_total = len(y_all)
    alpha_d, lam_d = 2.0, 0.03

    def make_oh(y):
        oh = np.zeros((len(y), 10), dtype=np.float32); oh[np.arange(len(y)), y] = 1.0; return oh
    def rot_imgs(imgs, angle):
        return np.stack([nd_rotate(im, angle, reshape=False, order=1, mode="nearest") for im in imgs]).astype(np.float32)

    for seed in range(20):
        rng = np.random.default_rng(3000 + seed)
        torch.manual_seed(3000 + seed)
        perm = rng.permutation(n_total)
        idx_tr, idx_ref, idx_te = perm[:950], perm[950:1250], perm[1250:]

        cnn = DigitsCNN().to(DEVICE)
        Xt = torch.tensor(X_img[idx_tr, None, :, :], device=DEVICE)
        yt = torch.tensor(y_all[idx_tr], dtype=torch.long, device=DEVICE)
        opt = torch.optim.AdamW(cnn.parameters(), lr=2.5e-3, weight_decay=1e-4)
        ce = nn.CrossEntropyLoss()
        for _ in range(45):
            p = torch.randperm(len(Xt), device=DEVICE)
            for i in range(0, len(Xt), 128):
                b = p[i:i + 128]
                opt.zero_grad(set_to_none=True); ce(cnn(Xt[b]), yt[b]).backward(); opt.step()
        cnn.eval()

        X_aug = [X_img[idx_tr].reshape(-1, 64)] + [rot_imgs(X_img[idx_tr], a).reshape(-1, 64) for a in [-60, -30, 30, 60, 90]]
        y_aug = [y_all[idx_tr]] * len(X_aug)
        X_aug.append(np.clip(X_img[idx_tr] + rng.normal(0, 0.35, size=X_img[idx_tr].shape), 0, 1).reshape(-1, 64))
        y_aug.append(y_all[idx_tr])
        gen = LogisticRegression(C=0.25, max_iter=300).fit(np.vstack(X_aug), np.concatenate(y_aug))

        def pred_cnn(imgs):
            with torch.no_grad():
                return torch.softmax(cnn(torch.tensor(imgs[:, None, :, :], dtype=torch.float32, device=DEVICE)), dim=1).cpu().numpy()

        F_ref, S_ref = pred_cnn(X_img[idx_ref]), gen.predict_proba(X_img[idx_ref].reshape(-1, 64))
        Y_ref, X_ref_f = make_oh(y_all[idx_ref]), X_img[idx_ref].reshape(-1, 64)
        L_ref = estimate_lipschitz_ref(X_ref_f, Y_ref, mode="knn_quantile", q=0.95, k=8, inflate=1.1)

        shifts = [
            ("Digits-Clean", X_img[idx_te], y_all[idx_te]),
            ("Digits-Rot30", rot_imgs(X_img[idx_te], 30.0), y_all[idx_te]),
            ("Digits-Rot60", rot_imgs(X_img[idx_te], 60.0), y_all[idx_te]),
            ("Digits-Rot90", rot_imgs(X_img[idx_te], 90.0), y_all[idx_te]),
            ("Digits-Noise0.4", np.clip(X_img[idx_te] + rng.normal(0, 0.4, size=X_img[idx_te].shape), 0, 1).astype(np.float32), y_all[idx_te]),
            ("Digits-Noise0.8", np.clip(X_img[idx_te] + rng.normal(0, 0.8, size=X_img[idx_te].shape), 0, 1).astype(np.float32), y_all[idx_te]),
            ("Digits-LabelSwap100%", X_img[idx_te], (y_all[idx_te] + 1) % 10),
        ]
        for sname, imgs_t, y_t in shifts:
            F_te, S_te, Y_te = pred_cnn(imgs_t), gen.predict_proba(imgs_t.reshape(-1, 64)), make_oh(y_t)
            X_te_f = imgs_t.reshape(-1, 64)
            e_te = 0.5 * np.sum(np.abs(F_te - Y_te), axis=1)
            e_s_te = 0.5 * np.sum(np.abs(S_te - Y_te), axis=1)
            cp = e_te <= e_s_te
            g_a, c_a, _ = gate_audited_kmc_3way(F_te, S_te, X_te_f, Y_te, e_te, e_s_te, X_ref_f, Y_ref, L_ref, alpha_d, lam_d, check_pass=cp, m_probe=20, seed=seed)
            g_v1, c_v1, _ = gate_auto_audited_kmc(F_te, S_te, X_te_f, Y_te, e_te, e_s_te, X_ref_f, Y_ref, F_ref, S_ref, L_ref, alpha_d, lam_d, check_pass=cp, m_probe=20, seed=seed)
            g_v2, c_v2, info2 = gate_auto_audited_kmc_v2(F_te, S_te, X_te_f, Y_te, e_te, e_s_te, X_ref_f, Y_ref, F_ref, S_ref, L_ref, alpha_d, lam_d, check_pass=cp, m_probe=20, seed=seed)
            rows.append(dict(
                shift=sname, seed=seed,
                Oracle=oracle_advantage(e_te, e_s_te, alpha_d),
                AlwaysOn=net_advantage(e_te, e_s_te, np.ones(len(e_te), bool), np.zeros(len(e_te), bool), alpha_d, lam_d),
                Audited_KMC=net_advantage(e_te, e_s_te, g_a, c_a, alpha_d, lam_d),
                Auto_v1=net_advantage(e_te, e_s_te, g_v1, c_v1, alpha_d, lam_d),
                Auto_v2=net_advantage(e_te, e_s_te, g_v2, c_v2, alpha_d, lam_d),
                v2_mode=info2["mode"],
            ))

    # ------------------------------------------------------------------
    # Part 2: 20-Seed Real California Housing (20,640 samples)
    # ------------------------------------------------------------------
    cal = fetch_california_housing()
    X_cal_raw, y_cal = cal.data.astype(np.float64), cal.target.astype(np.float64)
    lat, medinc = X_cal_raw[:, 6], X_cal_raw[:, 0]
    idx_socal = np.where(lat <= 34.5)[0]
    idx_central = np.where((lat > 34.5) & (lat <= 36.5))[0]
    idx_bay = np.where((lat > 36.5) & (lat <= 38.0))[0]
    idx_north = np.where(lat > 38.0)[0]
    idx_rich = np.where(medinc > 6.5)[0]
    alpha_c, lam_c = 1.0, 0.03

    for seed in range(20):
        rng = np.random.default_rng(4000 + seed)
        torch.manual_seed(4000 + seed)
        p_sc = rng.permutation(idx_socal)
        tr_i, ref_i, te_sc = p_sc[:4500], p_sc[4500:5200], p_sc[5200:6000]
        sc = StandardScaler().fit(X_cal_raw[tr_i])
        X_tr, X_ref = sc.transform(X_cal_raw[tr_i]), sc.transform(X_cal_raw[ref_i])
        y_tr, y_ref = y_cal[tr_i], y_cal[ref_i]

        spec = ResMLP(8, 1, hidden=128)
        train_torch_reg(spec, X_tr, y_tr, epochs=90, lr=2.5e-3, wd=1e-4, batch=256)
        gen = Ridge(alpha=10.0).fit(sc.transform(X_cal_raw[rng.choice(len(y_cal), 2000, replace=False)]), y_cal[rng.choice(len(y_cal), 2000, replace=False)])
        # Use same seed slice for gen
        rng_g = np.random.default_rng(4000 + seed + 1)
        ig = rng_g.choice(len(y_cal), 2000, replace=False)
        gen = Ridge(alpha=10.0).fit(sc.transform(X_cal_raw[ig]), y_cal[ig])

        def pred_s(Xs):
            with torch.no_grad():
                return spec(torch.tensor(Xs, dtype=torch.float32, device=DEVICE)).cpu().numpy().ravel()

        iref = rng.choice(len(X_ref), 400, replace=False)
        Xr_s, Yr_s = X_ref[iref], y_ref[iref]
        Fr_s, Sr_s = pred_s(Xr_s), gen.predict(Xr_s)
        L_ref = estimate_lipschitz_ref(Xr_s, Yr_s, mode="knn_quantile", q=0.95, k=10, inflate=1.1)
        sig_ref = estimate_noise_sigma_ref(Xr_s, Yr_s, k=6)

        for sname, idx_t, is_bub in [
            ("Cal-SoCal-InDist", te_sc, False),
            ("Cal-CentralCoast", rng.choice(idx_central, min(800, len(idx_central)), replace=False), False),
            ("Cal-BayArea", rng.choice(idx_bay, min(800, len(idx_bay)), replace=False), False),
            ("Cal-FarNorth", rng.choice(idx_north, min(800, len(idx_north)), replace=False), False),
            ("Cal-HighIncome", rng.choice(idx_rich, min(800, len(idx_rich)), replace=False), False),
            ("Cal-BubbleCrash-Target", te_sc, True),
        ]:
            X_te = sc.transform(X_cal_raw[idx_t])
            y_te = y_cal[idx_t].copy()
            if is_bub:
                y_te = 1.6 + 0.35 * (y_te - 2.0) - 0.8 * np.tanh(y_te - 2.5)
                S_te = np.full_like(y_te, float(np.mean(y_te)))
            else:
                S_te = gen.predict(X_te)
            F_te = pred_s(X_te)
            e_te, e_s_te = np.abs(F_te - y_te), np.abs(S_te - y_te)
            cp = e_te <= e_s_te
            g_a, c_a, _ = gate_audited_kmc_3way(F_te, S_te, X_te, y_te, e_te, e_s_te, Xr_s, Yr_s, L_ref, alpha_c, lam_c, check_pass=cp, m_probe=20, sigma=sig_ref, seed=seed)
            g_v1, c_v1, _ = gate_auto_audited_kmc(F_te, S_te, X_te, y_te, e_te, e_s_te, Xr_s, Yr_s, Fr_s, Sr_s, L_ref, alpha_c, lam_c, check_pass=cp, m_probe=20, sigma=sig_ref, seed=seed)
            g_v2, c_v2, info2 = gate_auto_audited_kmc_v2(F_te, S_te, X_te, y_te, e_te, e_s_te, Xr_s, Yr_s, Fr_s, Sr_s, L_ref, alpha_c, lam_c, check_pass=cp, m_probe=20, sigma=sig_ref, seed=seed)
            rows.append(dict(
                shift=sname, seed=seed,
                Oracle=oracle_advantage(e_te, e_s_te, alpha_c),
                AlwaysOn=net_advantage(e_te, e_s_te, np.ones(len(e_te), bool), np.zeros(len(e_te), bool), alpha_c, lam_c),
                Audited_KMC=net_advantage(e_te, e_s_te, g_a, c_a, alpha_c, lam_c),
                Auto_v1=net_advantage(e_te, e_s_te, g_v1, c_v1, alpha_c, lam_c),
                Auto_v2=net_advantage(e_te, e_s_te, g_v2, c_v2, alpha_c, lam_c),
                v2_mode=info2["mode"],
            ))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "v4d_heterogeneity_v2_20seed.csv"), index=False)

    summary = {}
    print("\n=== V4d SUMMARY: Auto-Audited-KMC v1 vs Heterogeneity-Aware v2 (20 seeds) ===")
    for sh, grp in df.groupby("shift"):
        p_v2_v1 = paired_wilcoxon_p(grp["Auto_v2"].values, grp["Auto_v1"].values, alt="greater")
        p_v2_ak = paired_wilcoxon_p(grp["Auto_v2"].values, grp["Audited_KMC"].values, alt="greater")
        hetero_frac = float(np.mean(grp["v2_mode"] == "Hetero-KMC-3Way"))
        rec = dict(
            Oracle=round(grp["Oracle"].mean(), 4),
            AlwaysOn=round(grp["AlwaysOn"].mean(), 4),
            Audited_KMC=round(grp["Audited_KMC"].mean(), 4),
            Auto_v1=round(grp["Auto_v1"].mean(), 4),
            Auto_v2=round(grp["Auto_v2"].mean(), 4),
            v2_ci95=[round(x, 4) for x in bootstrap_ci(grp["Auto_v2"].values)[1:]],
            v2_hetero_route_frac=round(hetero_frac, 2),
            p_v2_gt_v1=p_v2_v1,
            p_v2_gt_AuditedKMC=p_v2_ak,
        )
        summary[sh] = rec
        print(f"  {sh:24s} | AlwaysOn={rec['AlwaysOn']:+.4f} | AuditedKMC={rec['Audited_KMC']:+.4f} | "
              f"Auto-v1={rec['Auto_v1']:+.4f} | Auto-v2={rec['Auto_v2']:+.4f} (hetero={hetero_frac*100:3.0f}%, p_v2>v1={p_v2_v1:.2e})")

    # Overall mean across all 13 shifts!
    overall = {k: round(float(df[k].mean()), 4) for k in ["AlwaysOn", "Audited_KMC", "Auto_v1", "Auto_v2", "Oracle"]}
    summary["_OVERALL_13_SHIFTS"] = overall
    print(f"\nOVERALL MEAN ACROSS ALL 13 REAL SHIFTS (260 runs): {overall}")
    with open(os.path.join(OUT, "v4d_heterogeneity_v2_summary.json"), "w") as fp:
        json.dump(summary, fp, indent=2)
    print(f"=== V4d COMPLETE in {time.perf_counter()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
