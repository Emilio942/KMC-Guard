"""Generate publication-quality Phase 2 figures (fig5..fig8) with zero overlapping labels."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SYN = os.path.join(ROOT, "results", "phase2_synthetic")
NEU = os.path.join(ROOT, "results", "phase2_neural")
REAL = os.path.join(ROOT, "results", "phase2_real")
FOL = os.path.join(ROOT, "results", "phase2_followups")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COL = {
    "Oracle": "#111111",
    "AlwaysOn": "#8c564b",
    "Euclid-OracleTuned": "#1f77b4",
    "Euclid-Cal": "#aec7e8",
    "Sens-OracleTuned": "#ff7f0e",
    "Sens-sec-OracleTuned": "#ff7f0e",
    "LLC-OracleTuned": "#2ca02c",
    "LLC-Cal": "#98df8a",
    "KMC-2Way": "#bcbd22",
    "KMC-3Way": "#9467bd",
    "KMC-3Way-Est": "#9467bd",
    "Subspace-KMC-3Way": "#e377c2",
    "Audited-KMC": "#d62728",
    "Audited-Subspace-KMC": "#d62728",
    "Auto-Audited-KMC": "#c51b8a",
    "SeqAudit": "#17becf",
    "Audited-KMC+LocalGate(m=40)": "#d62728",
    "Probe-LocalGate(V_act)": "#17becf",
}


# ---------------------------------------------------------------------------
# Fig 5: KMC-3Way, Active Re-Anchoring, Theorem 8 Scaling, and E8 Recovery
# ---------------------------------------------------------------------------
def make_fig5():
    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)

    # (a) Gap closure vs Euclid-OracleTuned on E5, E6, E7 at lambda=0.05
    sm = pd.read_csv(os.path.join(SYN, "main_summary.csv"))
    sm05 = sm[np.isclose(sm.lam, 0.05)]
    scens = ["E5-offset", "E6-pitchfork", "E7-kink"]
    s_labs = ["E5 Offset\n(disconnected)", "E6 Pitchfork\n(target switch)", "E7 Kink\n(expert kink)"]
    pols = ["LLC-OracleTuned", "KMC-2Way", "KMC-3Way-Est", "Audited-KMC"]
    p_labs = ["LLC (Oracle-tuned)", "KMC-2Way (ablation)", "KMC-3Way (est. $L_y$)", "Audited-KMC (ours)"]
    x = np.arange(len(scens))
    w = 0.19
    for idx, (pol, plab) in enumerate(zip(pols, p_labs)):
        vals, chks = [], []
        for sc in scens:
            row = sm05[(sm05.scenario == sc) & (sm05.policy == pol)].iloc[0]
            vals.append(row.gc_vs_euclid_ot)
            chks.append(row.chk_mean * 100)
        bars = axs[0].bar(x + (idx - 1.5) * w, vals, width=w, color=COL[pol], label=plab, alpha=0.9)
        for b, c in zip(bars, chks):
            h = max(b.get_height(), 0.02)
            axs[0].text(b.get_x() + b.get_width() / 2, h + 0.025, f"{c:.0f}%",
                        ha="center", va="bottom", fontsize=6.5, color="#333333")
    axs[0].axhline(1.0, color="#111111", ls="--", lw=0.9, label="Oracle (GC = 1.0)")
    axs[0].set_xticks(x); axs[0].set_xticklabels(s_labs)
    axs[0].set_ylim(0, 1.18)
    axs[0].set_ylabel("Gap closure vs. Euclid (Oracle-tuned)")
    axs[0].set_title("(a) Gap closure & check rate (%, labels) at $\\lambda=0.05$")
    axs[0].legend(loc="lower right", frameon=True, framealpha=0.9)

    # (b) Theorem 8: Stream-size scaling n = 100..5000 (log-log) on E6-pitchfork
    f1 = pd.read_csv(os.path.join(FOL, "f1_stream_scaling.csv"))
    for pol, lab, mk in [("AlwaysOn", "Unsupervised (Euclid/Sens/AlwaysOn)", "s-"),
                         ("SeqAudit", "SeqAudit (Ville E-process, slope $-0.998$)", "o-"),
                         ("Audited-KMC", "Audited-KMC (slope $-1.002$)", "^--")]:
        g = f1[f1.policy == pol].groupby("n").agg(m=("regret", "mean"),
                                                  se=("regret", lambda v: v.std(ddof=1) / np.sqrt(len(v))))
        axs[1].errorbar(g.index, g.m, yerr=g.se, fmt=mk, color=COL[pol], label=lab, lw=1.6, ms=5, capsize=2.5)
    # Reference O(1/n) guide line and LLC 100%-check floor (lambda=0.05)
    ns = np.array([100, 5000], dtype=float)
    axs[1].axhline(0.05, color=COL["LLC-OracleTuned"], ls=":", lw=1.3, label="100%-check floor ($\\lambda=0.05$, Phase 1 LLC)")
    axs[1].plot(ns, 1.45 / ns, color="#555555", ls="-.", lw=1.0, label="Theory $O(1/n)$ slope")
    axs[1].set_xscale("log"); axs[1].set_yscale("log")
    axs[1].set_xlabel("Stream size $n$")
    axs[1].set_ylabel("Mean regret $\\Delta^\\star - \\Delta_{\\rm net}$")
    axs[1].set_title("(b) Target-switch audit regret vs. $n$ (E6, Thm. 8)")
    axs[1].legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.9)

    # (c) Breaking the Localized Target-Switch Barrier (E8)
    f3 = pd.read_csv(os.path.join(FOL, "f3_localized_recovery.csv"))
    for pol, lab, mk, col in [
        ("Oracle", "Oracle (per-sample)", "--", "#111111"),
        ("Audited-KMC+LocalGate(m=40)", "Audited-KMC + LocalGate (3.4% chk, GC=0.80)", "o-", "#d62728"),
        ("Probe-Local(m=30)", "Probe-LocalGate ($m=30$, 3.0% chk, GC=0.79)", "s-.", "#17becf"),
        ("Audited-KMC(StreamFallback)", "Audited-KMC (stream fallback only, GC=0.04)", "^:", "#9467bd"),
        ("AlwaysOn", "Unsupervised (Euclid/Sens/AlwaysOn)", "v-", "#8c564b"),
    ]:
        g = f3[f3.policy == pol].groupby("kappa").agg(m=("net", "mean"),
                                                      se=("net", lambda v: v.std(ddof=1) / np.sqrt(len(v))))
        axs[2].errorbar(g.index, g.m, yerr=g.se, fmt=mk, color=col, label=lab, lw=1.5, ms=5, capsize=2.5)
    axs[2].set_xlabel("Localized island target shift $\\kappa$ (on $[0.3, 0.7]$)")
    axs[2].set_ylabel("Net advantage $\\Delta_{\\rm net}$")
    axs[2].set_title("(c) E8 localized target switch: probe-local recovery")
    axs[2].legend(loc="upper right", fontsize=6.8, frameon=True, framealpha=0.9)

    fig.suptitle("Exact Kirszbraun-McShane Certificates (Thm. 3'/6), Sequential Auditing (Thm. 8), and Localized Switch Recovery",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig5_kmc_and_audit.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 6: Theorem 7 — Active Tangent-Plane Collapse & Saturation Collapse
# ---------------------------------------------------------------------------
def make_fig6():
    df = pd.read_csv(os.path.join(NEU, "n2a_active_collapse.csv"))
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.0), constrained_layout=True)

    act_styles = [
        ("ReLU", "o-", "#1f77b4"),
        ("GELU", "s-", "#ff7f0e"),
        ("SiLU", "^-", "#2ca02c"),
        ("Tanh", "D-", "#d62728"),
    ]
    # (a) Forward collapse W_loc_fwd / W_sec vs output dim m (fixed r=8, d=16)
    for act, mk, col in act_styles:
        g = df[df.act == act].groupby("m").agg(
            mean=("collapse_fwd", "mean"),
            se=("collapse_fwd", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
        )
        axs[0].errorbar(g.index, g["mean"], yerr=g["se"], fmt=mk, color=col, label=f"{act} MLP", lw=1.8, ms=6, capsize=3)
    aq = df[df.act == "Analytic-Quad"]
    axs[0].scatter([1], [aq.collapse_fwd.mean()], marker="*", s=160, color="#111111", zorder=5,
                   label="Analytic $f(x)=\\|Ax\\|^2$ ($C^\\infty$)")
    axs[0].axhline(1.0, color="#555555", ls="--", lw=0.9, label="Exact secant ($W_{\\rm loc}=W_{\\rm sec}$)")
    axs[0].set_xticks([1, 2, 4, 8])
    axs[0].set_xticklabels(["$m=1$\n(codim 7)", "$m=2$\n(codim 6)", "$m=4$\n(codim 4)", "$m=8$\n(codim 0)"])
    axs[0].set_ylim(0, 1.08)
    axs[0].set_xlabel("Output dimension $m$ (active rank $r=8$, input $d=16$)")
    axs[0].set_ylabel("Collapse ratio $\\mathcal{W}_{c^{\\rm loc}}(\\mu,\\nu) / W_1(f_\\#\\mu, f_\\#\\nu)$")
    axs[0].set_title("(a) Mechanism A: Active tangent-plane collapse (forward)")
    axs[0].legend(loc="upper left", frameon=True, framealpha=0.9)

    # (b) Reverse ratio W_loc_rev / W_sec (asymmetry + Tanh saturation!)
    for act, mk, col in act_styles:
        g = df[df.act == act].groupby("m").agg(
            mean=("collapse_rev", "mean"),
            se=("collapse_rev", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
        )
        axs[1].errorbar(g.index, g["mean"], yerr=g["se"], fmt=mk, color=col, label=f"{act} (reverse)", lw=1.8, ms=6, capsize=3)
    axs[1].scatter([1], [aq.collapse_rev.mean()], marker="*", s=160, color="#111111", zorder=5,
                   label="Analytic $f(x)=\\|Ax\\|^2$ (reverse)")
    axs[1].axhline(1.0, color="#555555", ls="--", lw=0.9)
    axs[1].annotate("Mechanism B:\nTanh Jacobian\nsaturation", xy=(1.05, 0.17), xytext=(2.2, 0.22),
                    arrowprops=dict(arrowstyle="->", color="#d62728"), fontsize=8, color="#d62728", fontweight="bold")
    axs[1].set_xticks([1, 2, 4, 8])
    axs[1].set_xticklabels(["$m=1$\n(codim 7)", "$m=2$\n(codim 6)", "$m=4$\n(codim 4)", "$m=8$\n(codim 0)"])
    axs[1].set_ylim(0, 1.85)
    axs[1].set_xlabel("Output dimension $m$ (active rank $r=8$, input $d=16$)")
    axs[1].set_ylabel("Reverse ratio $\\mathcal{W}_{c^{\\rm loc}}(\\nu,\\mu) / W_1(f_\\#\\mu, f_\\#\\nu)$")
    axs[1].set_title("(b) Reverse direction: 43-67x asymmetry & Tanh saturation")
    axs[1].legend(loc="lower right", frameon=True, framealpha=0.9)

    fig.suptitle("Theorem 7 — Local Sensitivity OT Collapse is Universal Across Smooth ($C^\\infty$) & ReLU Networks",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig6_tangent_collapse.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 7: Packing-Radius Barrier (Thm. 9) & High-Dim Scaling (d = 4..64)
# ---------------------------------------------------------------------------
def make_fig7():
    pb = pd.read_csv(os.path.join(SYN, "packing_barrier.csv"))
    diag = pd.read_csv(os.path.join(NEU, "n2b_dim_diagnostics.csv"))
    summ = pd.read_csv(os.path.join(NEU, "n2b_dim_scaling_summary.csv"))

    fig, axs = plt.subplots(1, 3, figsize=(14.5, 4.0), constrained_layout=True)

    # (a) Packing barrier: LOO check rate vs intrinsic dim r
    for n_ref, mk, col in [(200, "o-", "#d62728"), (600, "s-", "#9467bd"), (2000, "^-", "#1f77b4")]:
        g = pb[pb.n_ref == n_ref].groupby("r").agg(m=("p_loo_chk", "mean"),
                                                   se=("p_loo_chk", lambda v: v.std(ddof=1) / np.sqrt(len(v))))
        axs[0].errorbar(g.index, g.m, yerr=g.se, fmt=mk, color=col, label=f"$n_{{\\rm ref}}={n_ref}$", lw=1.8, ms=5.5, capsize=2.5)
    axs[0].axhline(0.35, color="#333333", ls="--", lw=0.9, label="Auto-route threshold ($p_{\\rm LOO}=0.35$)")
    axs[0].axvspan(0.7, 2.5, color="#2ca02c", alpha=0.08)
    axs[0].axvspan(4.5, 8.3, color="#d62728", alpha=0.07)
    axs[0].text(1.5, 0.85, "KMC-3Way\nsharp", ha="center", fontsize=7.5, color="#2ca02c", fontweight="bold")
    axs[0].text(6.6, 0.20, "Packing barrier\n(use SeqAudit)", ha="center", fontsize=7.5, color="#d62728", fontweight="bold")
    axs[0].set_xticks([1, 2, 3, 4, 6, 8])
    axs[0].set_xlabel("Intrinsic target dimension $r$")
    axs[0].set_ylabel("In-distribution LOO KMC check rate $p_{\\rm LOO}$")
    axs[0].set_title("(a) Intrinsic-dim packing barrier (Thm. 9)")
    axs[0].legend(loc="center right", fontsize=7, frameon=True, framealpha=0.9)

    # (b) Ambient vs Active-Subspace scaling d = 4..64 (fixed r=4)
    gd = diag.groupby("d").mean(numeric_only=True)
    axs[1].plot(gd.index, gd.w1_floor, "o-", color="#1f77b4", lw=1.8, label="Ambient $W_1$ null floor")
    axs[1].plot(gd.index, gd.nn_dist_amb, "s--", color="#aec7e8", lw=1.8, label="Ambient 1-NN dist $\\rho_0^{\\rm amb}$")
    axs[1].plot(gd.index, gd.nn_dist_sub, "^-", color="#d62728", lw=1.8, label="Active-subspace 1-NN $\\rho_0^{\\rm sub}$ ($r=4$)")
    axs[1].plot(gd.index, gd.wc_floor, "D-", color="#ff7f0e", lw=1.8, label="Pushforward $W_{1,c}$ null floor")
    axs[1].set_xscale("log", base=2); axs[1].set_xticks([4, 8, 16, 32, 64]); axs[1].set_xticklabels(["4", "8", "16", "32", "64"])
    axs[1].set_xlabel("Ambient input dimension $d$ (core rank $r=4$)")
    axs[1].set_ylabel("Distance (in-distribution reference draws)")
    axs[1].set_title("(b) Curse of ambient $d$ broken by $V_{\\rm act}$ & $f_\\#$")
    axs[1].legend(loc="upper left", fontsize=7.2, frameon=True, framealpha=0.9)

    # (c) High-dim gating on S2 (misaligned) and S4 (pitchfork) across d=8..64
    for scen, ls, tag in [("S4-pitchfork", "-", "S4"), ("S2-nullspace-misaligned", "--", "S2")]:
        for pol, col, mk, plab in [
            ("Oracle", "#111111", "none", "Oracle"),
            ("SeqAudit", "#17becf", "o", "SeqAudit / Auto-KMC (2-5% chk)"),
            ("Euclid-OracleTuned", "#1f77b4", "s", "Euclid (Oracle-tuned)"),
            ("LLC-OracleTuned", "#2ca02c", "^", "LLC (Oracle-tuned, 100% chk)"),
        ]:
            sub = summ[(summ.scenario == scen) & (summ.policy == pol)].sort_values("d")
            sub = sub[sub.d >= 8]
            lab = f"{plab} ({tag})" if scen == "S4-pitchfork" else None
            axs[2].plot(sub.d, sub.net_mean, ls=ls, marker=mk if mk != "none" else None,
                        color=col, lw=1.6, ms=4.8, label=lab)
    axs[2].text(40, 0.195, "S4 Pitchfork (solid)", fontsize=7.5, color="#333333", fontweight="bold")
    axs[2].text(14, 0.056, "S2 Misaligned (dashed)", fontsize=7.5, color="#333333", fontweight="bold")
    axs[2].set_ylim(-0.01, 0.235)
    axs[2].set_xscale("log", base=2); axs[2].set_xticks([8, 16, 32, 64]); axs[2].set_xticklabels(["8", "16", "32", "64"])
    axs[2].set_xlabel("Ambient input dimension $d$")
    axs[2].set_ylabel("Mean net advantage $\\Delta_{\\rm net}$")
    axs[2].set_title("(c) High-dim neural gating: S4 & S2 ($d=8\\to 64$)")
    axs[2].legend(loc="lower left", bbox_to_anchor=(0.01, 0.43), fontsize=6.5, frameon=True, framealpha=0.92)

    fig.suptitle("Theorem 9 — Intrinsic-Dimension Packing Barrier & Dimension-Free Auditing ($d = 4 \\to 64$)",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig7_packing_and_dim_scaling.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 8: Robustness (L_y, Check Noise, Label Noise) + Duffing ODE + Real Data
# ---------------------------------------------------------------------------
def make_fig8():
    ly = pd.read_csv(os.path.join(SYN, "ly_sensitivity.csv"))
    ni = pd.read_csv(os.path.join(SYN, "noise_imperfect.csv"))
    duff = pd.read_csv(os.path.join(REAL, "n3_duffing_streams.csv"))
    dig_s = pd.read_csv(os.path.join(REAL, "n4a_digits_summary.csv"))
    diab_s = pd.read_csv(os.path.join(REAL, "n4b_diabetes_summary.csv"))

    fig, axs = plt.subplots(2, 2, figsize=(12.2, 7.6), constrained_layout=True)

    # (a) L_y misspecification sensitivity on E4 & E5
    ax = axs[0, 0]
    for scen, ls in [("E4-extrapolation", "-"), ("E5-offset", "--")]:
        for pol, col, mk in [("Audited-KMC", "#d62728", "o"), ("KMC-3Way", "#9467bd", "s"), ("LLC-Cal", "#2ca02c", "^")]:
            g = ly[(ly.scenario == scen) & (ly.policy == pol)].groupby("L_mult").net.mean()
            ax.plot(g.index, g.values, ls=ls, marker=mk, color=col, lw=1.6, ms=4.8,
                    label=f"{pol} ({scen[:2]})")
    ax.axvline(1.0, color="#333333", ls=":", lw=1.0)
    ax.set_xscale("log", base=2); ax.set_xticks([0.25, 0.5, 1.0, 2.0, 4.0]); ax.set_xticklabels(["0.25x", "0.5x", "1x", "2x", "4x"])
    ax.set_xlabel("Misspecification ratio $\\hat L_y / L_y^{\\rm true}$")
    ax.set_ylabel("Mean net advantage $\\Delta_{\\rm net}$")
    ax.set_title("(a) Robustness to misspecified $\\hat L_y$ (overestimation harmless)")
    ax.legend(ncol=2, fontsize=6.8, loc="center right", bbox_to_anchor=(0.99, 0.56), frameon=True, framealpha=0.95)

    # (b) Imperfect check flip rate eta & label noise sigma on E7
    ax = axs[0, 1]
    e7_chk = ni[(ni.exp == "imperfect_check") & (ni.scenario == "E7-kink")]
    for pol, col, mk, lab in [
        ("KMC-3Way-NoiseAware", "#9467bd", "o-", "KMC-3Way vs check error $\\eta$ (0% chk!)"),
        ("LLC-Cal", "#2ca02c", "s-", "LLC-Cal vs check error $\\eta$"),
    ]:
        g = e7_chk[e7_chk.policy == pol].groupby("param").net.mean()
        ax.plot(g.index, g.values, mk, color=col, lw=1.8, ms=5.5, label=lab)
    e7_lbl = ni[(ni.exp == "label_noise") & (ni.scenario == "E7-kink")]
    for pol, col, mk, lab in [
        ("KMC-3Way-SigmaBand", "#d62728", "^--", "KMC-3Way ($\\hat\\sigma$-band) vs label noise $\\sigma$"),
        ("KMC-3Way-NoSigma", "#ff7f0e", "v:", "KMC-3Way (naive $\\sigma=0$) vs label noise $\\sigma$"),
    ]:
        g = e7_lbl[e7_lbl.policy == pol].groupby("param").net.mean()
        ax.plot(g.index, g.values, mk, color=col, lw=1.6, ms=5.5, label=lab)
    ax.set_xlabel("Noise level (check flip prob. $\\eta$ or label noise std $\\sigma$)")
    ax.set_ylabel("Mean net advantage $\\Delta_{\\rm net}$ (E7)")
    ax.set_title("(b) Imperfect checks ($\\eta$) & calibration noise ($\\sigma$) on E7")
    ax.legend(loc="lower left", fontsize=7, frameon=True, framealpha=0.9)

    # (c) Physical Duffing ODE D3-bifurcation trajectory
    ax = axs[1, 0]
    d3 = duff[duff.scenario == "D3-bifurcation"]
    for pol, col, mk, lab in [
        ("Oracle", "#111111", "--", "Oracle"),
        ("Audited-Subspace-KMC", "#d62728", "o-", "Audited-Subspace-KMC (4.1% chk, GC=0.965)"),
        ("Euclid-OracleTuned", "#1f77b4", "s:", "Euclid / Sens (Oracle-tuned, blind)"),
        ("Subspace-KMC-3Way", "#e377c2", "^-.", "Subspace-KMC (unaudited)"),
        ("AlwaysOn", "#8c564b", "v:", "AlwaysOn"),
    ]:
        g = d3[d3.policy == pol].groupby("rho").net.mean()
        ax.plot(g.index, g.values, mk, color=col, lw=1.6, ms=4.5, label=lab)
    ax.axvline(0.0, color="#333333", ls=":", lw=1.0)
    ax.text(0.05, 0.14, "Double-well\nbifurcation ($\\kappa > 0$)", fontsize=7.5, color="#333333")
    ax.axhline(0.0, color="#555555", lw=0.7)
    ax.set_xlabel("Stiffness parameter $\\kappa$ (single-well $\\kappa<0 \\to$ double-well $\\kappa>0$)")
    ax.set_ylabel("Net advantage $\\Delta_{\\rm net}$")
    ax.set_title("(c) Physical Duffing ODE ($d=6, m=2$): D3 bifurcation")
    ax.legend(loc="upper right", fontsize=7, frameon=True, framealpha=0.95)

    # (d) Real-world benchmarks: UCI Digits (R3-rot90) & Clinical Diabetes (C1-BMI, C2-assay)
    ax = axs[1, 1]
    tasks = [
        ("Digits R3\n(rot90, 64D)", dig_s[dig_s.scenario == "R3-rot90-mix"]),
        ("Diabetes C1\n(BMI shift, 10D)", diab_s[diab_s.scenario == "C1-BMI-subpop-shift"]),
        ("Diabetes C2\n(assay shift, 10D)", diab_s[diab_s.scenario == "C2-assay-target-shift"]),
    ]
    pols = ["Euclid-OracleTuned", "Sens-sec-OracleTuned", "Auto-Audited-KMC", "Audited-Subspace-KMC", "Oracle"]
    plabs = ["Euclid (OT)", "Sens-sec (OT)", "Auto-Audited", "Audited-Sub-KMC", "Oracle"]
    x = np.arange(len(tasks))
    w = 0.16
    for i, (pol, plab) in enumerate(zip(pols, plabs)):
        ms, ses = [], []
        for _, df_t in tasks:
            r = df_t[df_t.policy == pol].iloc[0]
            ms.append(r.net_mean); ses.append(r.net_se)
        ax.bar(x + (i - 2) * w, ms, yerr=ses, width=w, color=COL[pol], label=plab, alpha=0.9, capsize=2)
    ax.axhline(0.0, color="#333333", lw=0.7)
    ax.set_xticks(x); ax.set_xticklabels([t[0] for t in tasks])
    ax.set_ylabel("Mean net advantage $\\Delta_{\\rm net}$ ($\\pm 1$ SE)")
    ax.set_title("(d) Real-world benchmarks: UCI Digits & Clinical Diabetes")
    ax.legend(ncol=2, loc="upper right", fontsize=7, frameon=True, framealpha=0.9)

    fig.suptitle("Robustness Analysis (Misspecified $L_y$, Noisy Checks & Labels) and Physical / Real-World Validation",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig8_robustness_and_real.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    print("Generated fig5..fig8 cleanly in", FIG)
