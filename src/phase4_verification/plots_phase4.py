"""Generate publication-grade Phase 4 Multi-Seed Verification Figures (fig12..fig15)."""
from __future__ import annotations

import json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "phase4_verification")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 9.8,
    "axes.labelsize": 8.8,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ---------------------------------------------------------------------------
# Fig 12: Multi-Seed Symbolic Regression (V2) — PhySO vs SymRegg vs pykan
# ---------------------------------------------------------------------------
def make_fig12():
    df_sum = pd.read_csv(os.path.join(RES, "v2_sr_multiseed_summary.csv"))
    raw = json.load(open(os.path.join(RES, "v2_sr_multiseed_raw.json")))

    fig, axs = plt.subplots(1, 3, figsize=(15.0, 4.2), constrained_layout=True)

    # (a) Held-out Test R2 with 95% Bootstrap CIs across all 4 tasks
    tasks = ["F1-Standard", "F1-HardNonlinear", "F2-VilleStop-HQ", "F3-Collapse"]
    tlabs = ["F1-Std", "F1-HardNL", "F2-VilleHQ", "F3-Collapse"]
    tools = [("PhySO", "#2ca02c"), ("SymRegg", "#1f77b4"), ("pykan", "#d62728")]
    x = np.arange(len(tasks))
    w = 0.25
    for i, (tool, col) in enumerate(tools):
        means, lo_e, hi_e = [], [], []
        for t in tasks:
            row = df_sum[(df_sum.task == t) & (df_sum.tool == tool)]
            if len(row) and np.isfinite(row.r2_mean.iloc[0]):
                m = float(row.r2_mean.iloc[0])
                lo = max(0.0, m - float(row.r2_ci_lo.iloc[0]))
                hi = max(0.0, float(row.r2_ci_hi.iloc[0]) - m)
                means.append(max(m, 0.0))
                lo_e.append(lo); hi_e.append(hi)
            else:
                means.append(0.0); lo_e.append(0.0); hi_e.append(0.0)
        axs[0].bar(x + (i - 1) * w, means, width=w, color=col, alpha=0.88,
                   yerr=[lo_e, hi_e], capsize=3, error_kw={"lw": 1.1}, label=tool)
    axs[0].set_xticks(x); axs[0].set_xticklabels(tlabs)
    axs[0].set_ylim(0.55, 1.04)
    axs[0].set_ylabel("Held-out Test $R^2$ (mean $\\pm$ 95% CI)")
    axs[0].set_title("(a) Multi-seed in-distribution test $R^2$")
    axs[0].legend(loc="lower left", frameon=True, framealpha=0.92)

    # (b) 400x Unit-Rescaling Survival Rate & Worst-Case OOD R2 on F1-Standard & F1-HardNonlinear
    f1_tasks = ["F1-Standard", "F1-HardNonlinear"]
    x2 = np.arange(len(f1_tasks))
    for i, (tool, col) in enumerate(tools):
        pass_rates = []
        for t in f1_tasks:
            row = df_sum[(df_sum.task == t) & (df_sum.tool == tool)]
            val = float(row.ood_400x_pass90_rate.iloc[0]) * 100.0 if len(row) and pd.notna(row.ood_400x_pass90_rate.iloc[0]) else 0.0
            pass_rates.append(val)
        bars = axs[1].bar(x2 + (i - 1) * w, pass_rates, width=w, color=col, alpha=0.88, label=tool)
        for b, v in zip(bars, pass_rates):
            axs[1].text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axs[1].set_xticks(x2); axs[1].set_xticklabels(["F1-Standard\n(8/15/10 seeds)", "F1-HardNonlinear\n(8/15/10 seeds)"])
    axs[1].set_ylim(0, 118)
    axs[1].set_ylabel("Seeds with $\\min_{k\\in[0.05,20]} R^2 \\geq 0.90$ (%)")
    axs[1].set_title("(b) 400$\\times$ Physical unit-rescaling survival rate")
    axs[1].legend(loc="upper right", frameon=True, framealpha=0.92)

    # (c) Reliability / Crash Rate + Z3 Audit Pass Rate
    cats = ["PhySO\nZ3 Pass (F1)", "SymRegg\nZ3 Pass (F1)", "pykan\nCrash (All)", "SymRegg\nBroken .predict()"]
    p_z3 = np.mean([bool(r["z3_audit"].get("passed_all", False)) for r in raw if r["tool"] == "PhySO" and "z3_audit" in r]) * 100
    s_z3 = np.mean([bool(r["z3_audit"].get("passed_all", False)) for r in raw if r["tool"] == "SymRegg" and "z3_audit" in r]) * 100
    k_cr = np.mean([r["status"] != "ok" for r in raw if r["tool"] == "pykan"]) * 100
    s_br = np.mean([(not np.isfinite(r.get("broken_predict_r2", 0.0))) or (r.get("broken_predict_r2", 0.0) < r["r2_test"] - 0.5)
                    for r in raw if r["tool"] == "SymRegg" and r["status"] == "ok"]) * 100
    vals_c = [p_z3, s_z3, k_cr, s_br]
    cols_c = ["#2ca02c", "#1f77b4", "#d62728", "#ff7f0e"]
    bars_c = axs[2].bar(np.arange(len(cats)), vals_c, width=0.55, color=cols_c, alpha=0.88)
    for b, v in zip(bars_c, vals_c):
        axs[2].text(b.get_x() + b.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    axs[2].set_xticks(np.arange(len(cats))); axs[2].set_xticklabels(cats, fontsize=7.6)
    axs[2].set_ylim(0, 118)
    axs[2].set_ylabel("Rate across all seeds (%)")
    axs[2].set_title("(c) Z3 physical audit pass rate vs. tool failure rates")

    fig.suptitle("Phase 4 (Suite V2) — Multi-Seed Symbolic Regression Hardening & Strongly Nonlinear F1 Regime",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig12_phase4_sr_multiseed_and_hard_f1.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 13: PySINDy 4-System 15-Seed Generalization & Safe-PySINDy Phase Diagram
# ---------------------------------------------------------------------------
def make_fig13():
    v3_sum = json.load(open(os.path.join(RES, "v3_pysindy_summary.json")))["per_system_shifted"]
    df_pd = pd.read_csv(os.path.join(RES, "v3_pysindy_phase_diagram.csv"))

    fig, axs = plt.subplots(1, 2, figsize=(14.4, 4.3), gridspec_kw={"width_ratios": [1.55, 1.0]}, constrained_layout=True)

    # (a) 15-seed post-bifurcation advantage across all 7 ODE configs (95% CIs)
    order = ["Duffing", "VanDerPol", "Lorenz-Short", "Lorenz-Medium", "Pendulum-Fourier", "Pendulum-LargeFourier", "Pendulum-PolyMisspec"]
    labs = ["Duffing\n(Pitchfork)", "VanDerPol\n(Hopf)", "Lorenz\n(Short)", "Lorenz\n(1 Lyap.)", "Pendulum\n(Fourier)", "Pend. Large\n(Fourier)", "Pend. Large\n(Poly Misspec)"]
    x = np.arange(len(order))
    w = 0.19
    series = [
        ("AlwaysOn (stale MLP)", "always_on", "#8c564b"),
        ("Fixed-Expert Oracle", "fixed_oracle", "#333333"),
        ("Phase 2 Audited", "phase2_audited", "#9467bd"),
        ("Safe-PySINDy (vetted)", "sindy_safe", "#2ca02c"),
    ]
    for i, (lab, key, col) in enumerate(series):
        means = [v3_sum[s][key]["mean"] for s in order]
        lo_e = [max(0.0, v3_sum[s][key]["mean"] - v3_sum[s][key]["ci95"][0]) for s in order]
        hi_e = [max(0.0, v3_sum[s][key]["ci95"][1] - v3_sum[s][key]["mean"]) for s in order]
        axs[0].bar(x + (i - 1.5) * w, means, width=w, color=col, alpha=0.9,
                   yerr=[lo_e, hi_e], capsize=2.5, error_kw={"lw": 1.0}, label=lab)
    axs[0].axhline(0.0, color="#222222", lw=0.8)
    axs[0].set_xticks(x); axs[0].set_xticklabels(labs, fontsize=7.6)
    axs[0].set_ylabel("Post-bifurcation net advantage $\\Delta_{\\rm net}$ (15 seeds $\\pm$ 95% CI)")
    axs[0].set_title("(a) 15-Seed generalization across 4 nonlinear ODE families (all $p \\leq 0.015$ vs Oracle)")
    axs[0].legend(loc="upper left", frameon=True, framealpha=0.92)

    # (b) Duffing (noise x n_probe) Phase Diagram: Raw vs Safe-PySINDy
    for np_v, ls, col in [(3, ":", "#d62728"), (5, "-", "#2ca02c"), (8, "--", "#1f77b4")]:
        sub = df_pd[df_pd.n_probe == np_v].groupby("noise")[["sindy_raw", "sindy_safe"]].mean()
        axs[1].plot(sub.index, sub.sindy_safe, marker="o", ls=ls, color=col, lw=1.9, ms=5,
                    label=f"Safe-PySINDy ($n_{{\\rm probe}}={np_v}$)")
        if np_v == 3:
            axs[1].plot(sub.index, sub.sindy_raw, marker="x", ls="-.", color="#ff7f0e", lw=1.5, ms=5.5,
                        label="Raw PySINDy ($n_{\\rm probe}=3$ — turns neg.!)")
    axs[1].axhline(0.0, color="#222222", lw=0.8)
    axs[1].set_xlabel("Trajectory observation noise $\\sigma_{\\rm obs}$")
    axs[1].set_ylabel("Net advantage $\\Delta_{\\rm net}$ (10 seeds)")
    axs[1].set_title("(b) Safe-PySINDy phase diagram: prevents blowups at high $\\sigma$")
    axs[1].legend(loc="lower left", fontsize=7.0, frameon=True, framealpha=0.93)

    fig.suptitle("Phase 4 (Suite V3) — 15-Seed PySINDy ODE Generalization & Holdout-Validated Safe-PySINDy Guard",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig13_phase4_pysindy_4systems.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 14: 20-Seed GPU Verification — Collapse, Real CNN + Cal Housing Auto-v2, L_hat Sweep
# ---------------------------------------------------------------------------
def make_fig14():
    v4 = json.load(open(os.path.join(RES, "v4_summary_and_stats.json")))
    v4d = json.load(open(os.path.join(RES, "v4d_heterogeneity_v2_summary.json")))
    df_ly = pd.read_csv(os.path.join(RES, "v4c_ly_sensitivity_20seed.csv"))

    fig, axs = plt.subplots(1, 3, figsize=(15.2, 4.3), gridspec_kw={"width_ratios": [0.9, 1.55, 0.95]}, constrained_layout=True)

    # (a) 20-seed Theorem 7 Collapse with 95% CIs
    ms = [1, 2, 4, 8, 16]
    c_mn = [v4["v4a1_collapse"][str(m)]["collapse_mean"] for m in ms]
    c_lo = [c_mn[i] - v4["v4a1_collapse"][str(m)]["ci95"][0] for i, m in enumerate(ms)]
    c_hi = [v4["v4a1_collapse"][str(m)]["ci95"][1] - c_mn[i] for i, m in enumerate(ms)]
    asym = [v4["v4a1_collapse"][str(m)]["asym_mean"] for m in ms]
    axs[0].errorbar(ms, c_mn, yerr=[c_lo, c_hi], fmt="o-", color="#1f77b4", lw=2.0, capsize=4, label="$W_{\\rm fwd}/W_{\\rm sec}$ (left)")
    axs[0].set_xscale("log", base=2); axs[0].set_xticks(ms); axs[0].set_xticklabels([str(m) for m in ms])
    axs[0].set_ylim(0, 1.02)
    axs[0].set_xlabel("Output dimension $m$ (fixed active rank $r=8$)")
    axs[0].set_ylabel("Collapse ratio $W_{\\rm fwd}/W_{\\rm sec}$", color="#1f77b4")
    ax0r = axs[0].twinx(); ax0r.spines["top"].set_visible(False)
    ax0r.plot(ms, asym, "s--", color="#d62728", lw=1.6, ms=5, label="$W_{\\rm rev}/W_{\\rm fwd}$ (right)")
    ax0r.set_ylabel("Asymmetry $W_{\\rm rev}/W_{\\rm fwd}$", color="#d62728")
    ax0r.tick_params(axis="y", colors="#d62728")
    axs[0].set_title("(a) Thm. 7 Collapse (20 seeds, all $p<10^{-6}$)")

    # (b) 20-seed Real Benchmarks: Auto-v1 vs Auto-v2 (Heterogeneity-Aware)
    sh_keys = ["Cal-HighIncome", "Cal-FarNorth", "Cal-BubbleCrash-Target", "Digits-Rot30", "Digits-Noise0.4", "Digits-Rot60"]
    sh_labs = ["Cal\nHighInc", "Cal\nFarNorth", "Cal\nBubble*", "CNN\nRot30", "CNN\nNoise0.4", "CNN\nRot60"]
    x = np.arange(len(sh_keys)); w = 0.19
    for i, (lab, key, col) in enumerate([
        ("AlwaysOn", "AlwaysOn", "#8c564b"),
        ("Audited-KMC (Ph.2)", "Audited_KMC", "#1f77b4"),
        ("Auto-v1 (Ph.2)", "Auto_v1", "#ff7f0e"),
        ("Auto-v2 (Ph.4 NEW)", "Auto_v2", "#2ca02c"),
    ]):
        vals = [v4d[k][key] for k in sh_keys]
        axs[1].bar(x + (i - 1.5) * w, vals, width=w, color=col, alpha=0.9, label=lab)
    axs[1].axhline(0.0, color="#222222", lw=0.8)
    axs[1].set_xticks(x); axs[1].set_xticklabels(sh_labs, fontsize=7.6)
    axs[1].set_ylabel("Net advantage $\\Delta_{\\rm net}$ (20 seeds)")
    axs[1].set_title("(b) 20-Seed Real CNN + California Housing: Auto-v2 fixes hetero gap")
    axs[1].legend(loc="lower right", fontsize=6.7, frameon=True, framealpha=0.92)

    # (c) L_hat Misspecification Sensitivity on Cal-BubbleCrash-Target (20 seeds)
    bub = df_ly[df_ly["shift"] == "Cal-BubbleCrash-Target"]
    for m, col, mk in [("KMC-3Way", "#d62728", "v--"), ("Audited-KMC-3Way", "#1f77b4", "s-."), ("Auto-Audited-KMC", "#2ca02c", "o-")]:
        g = bub[bub.method == m].groupby("ly_mult")["delta"].mean()
        axs[2].plot(g.index, g.values, mk, color=col, lw=1.8, ms=5, label=m)
    axs[2].axhline(0.0, color="#222222", lw=0.7)
    axs[2].set_xlabel("Lipschitz misspecification factor $\\hat L_y / L_{\\rm cal}$")
    axs[2].set_ylabel("Net advantage $\\Delta_{\\rm net}$ (20 seeds)")
    axs[2].set_title("(c) $\\hat L_y$ robustness (Cal-BubbleCrash)")
    axs[2].legend(loc="lower right", fontsize=7.0, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 4 (Suites V4 & V4d) — 20-Seed RTX 3060 GPU Verification & Heterogeneity-Aware Auto-v2",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig14_phase4_real_20seed_and_v2.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 15: Suite V1 Ville Anytime Type-I Audit (10,000 streams) & V4a-2 Dim Scaling
# ---------------------------------------------------------------------------
def make_fig15():
    v1 = json.load(open(os.path.join(RES, "v1_formal_and_falsification.json")))
    df_dim = pd.read_csv(os.path.join(RES, "v4a_dim_scaling_20seed.csv"))

    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.1), constrained_layout=True)

    # (a) 10,000-stream Ville Anytime Type-I validity across 5 null distributions
    pd_v = v1["ville_type1_10k"]["per_distribution"]
    dnames = list(pd_v.keys())
    dlabs = ["Rademacher\n(mean 0)", "Uniform\n(mean 0)", "Skewed\n(mean 0)", "Pos. Margin\n(+0.05)", "Sparse Spikes\n(mean 0)"]
    fr = [pd_v[k]["false_reject_rate"] * 100 for k in dnames]
    ts = [pd_v[k]["two_sided_alarm_rate"] * 100 for k in dnames]
    x = np.arange(len(dnames)); w = 0.34
    axs[0].bar(x - w / 2, fr, width=w, color="#1f77b4", alpha=0.9, label="One-sided false-reject $P(\\exists t: K_t^- \\geq 2/\\delta)$")
    axs[0].bar(x + w / 2, ts, width=w, color="#ff7f0e", alpha=0.85, label="Two-sided alarm $P(\\exists t: \\max K_t^\\pm \\geq 2/\\delta)$")
    axs[0].axhline(2.5, color="#1f77b4", ls="--", lw=1.2, label="Nominal one-sided bound $\\delta/2 = 2.5\\%$")
    axs[0].axhline(5.0, color="#d62728", ls=":", lw=1.2, label="Nominal two-sided bound $\\delta = 5.0\\%$")
    axs[0].set_xticks(x); axs[0].set_xticklabels(dlabs, fontsize=7.6)
    axs[0].set_ylim(0, 6.4)
    axs[0].set_ylabel("Empirical anytime stopping rate (%)")
    axs[0].set_title("(a) 10,000-Stream Ville anytime Type-I validity ($T=250$, $\\delta=0.05$)")
    axs[0].legend(loc="upper right", fontsize=6.6, frameon=True, framealpha=0.93)

    # (b) 20-seed Ambient Dimension Scaling d=4..128 (TargetSwitch-Flip)
    tf = df_dim[df_dim["shift"] == "TargetSwitch-Flip"]
    ds = [4, 8, 16, 32, 64, 128]
    for m, col, mk in [
        ("AlwaysOn", "#8c564b", "v:"),
        ("Unsupervised-W1", "#d62728", "x--"),
        ("KMC-Isotropic", "#ff7f0e", "^-."),
        ("Audited-KMC-3Way", "#1f77b4", "s-"),
        ("Auto-Audited-KMC", "#2ca02c", "o-"),
    ]:
        g = tf[tf.method == m].groupby("d")["delta"].mean()
        axs[1].plot(ds, [g.loc[d] for d in ds], mk, color=col, lw=1.8, ms=5.5, label=m)
    axs[1].axhline(0.0, color="#222222", lw=0.8)
    axs[1].set_xscale("log", base=2); axs[1].set_xticks(ds); axs[1].set_xticklabels([str(d) for d in ds])
    axs[1].set_xlabel("Ambient input dimension $d$ (intrinsic rank $r=4$)")
    axs[1].set_ylabel("Net advantage $\\Delta_{\\rm net}$ (20 seeds)")
    axs[1].set_title("(b) Target-side sign flip ($d=4..128$): Unsupervised W1 blind at all $d$")
    axs[1].legend(loc="center right", fontsize=7.2, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 4 (Suites V1 & V4a-2) — Formal Anytime Validity & High-Dimensional Target-Switch Scaling",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig15_phase4_formal_and_ville_audit.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig12()
    make_fig13()
    make_fig14()
    make_fig15()
    print("Generated fig12..fig15 cleanly in", FIG)
