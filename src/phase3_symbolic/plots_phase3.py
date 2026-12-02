"""Generate publication-quality Phase 3 figures (fig9..fig11) clearly marked as
Phase 3: Neuro-Symbolic & Formal Formula Discovery Toolbox.
"""
from __future__ import annotations

import json, os
import numpy as np
import pandas as pd
import sympy as sp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RES = os.path.join(ROOT, "results", "phase3_symbolic")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.4,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 160,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def _eval_sym(fstr: str, var_names: list[str], X: np.ndarray, protected_log: bool = False) -> np.ndarray:
    s = str(fstr).strip()
    if s.startswith("[") and s.endswith("]"):
        s = s[1:-1].strip()
    s = s.replace("Exp(", "exp(").replace("Log(", "log(").replace("Sqrt(", "sqrt(")
    syms = [sp.Symbol(nm) for nm in var_names]
    expr = sp.sympify(s, locals={nm: sp.Symbol(nm) for nm in var_names})
    if protected_log:
        expr = expr.replace(sp.log, lambda arg: sp.log(sp.Abs(arg)))
    fn = sp.lambdify(syms, expr, modules=["numpy"])
    out = fn(*[X[:, j] for j in range(X.shape[1])])
    return np.broadcast_to(np.asarray(out, dtype=float), (len(X),)).copy()


# ---------------------------------------------------------------------------
# Fig 9: PySINDy Bifurcation Discovery & Closed-Loop Replacement + Z3/egglog
# ---------------------------------------------------------------------------
def make_fig9():
    disc = pd.read_csv(os.path.join(RES, "pysindy_discovery.csv"))
    loop = pd.read_csv(os.path.join(RES, "pysindy_gating_loop.csv"))
    z3_d = json.load(open(os.path.join(RES, "z3_verification.json")))

    fig, axs = plt.subplots(1, 3, figsize=(14.8, 4.1), constrained_layout=True)

    # (a) PySINDy structural recovery & rollout error vs noise (n_traj=6)
    d6 = disc[disc.n_traj == 6].groupby("noise_std").agg(
        exact=("exact_struct", "mean"), sign=("sign_ok", "mean"), err=("rollout_l2", "mean")
    ).reset_index()
    x = np.arange(len(d6))
    w = 0.28
    axs[0].bar(x - w / 2, d6.exact * 100, width=w, color="#1f77b4", label="Exact ODE structure (%)")
    axs[0].bar(x + w / 2, d6.sign * 100, width=w, color="#2ca02c", label="Bifurcation sign $\\mathrm{sgn}(\\hat\\kappa)$ (%)")
    axs[0].set_xticks(x)
    axs[0].set_xticklabels([f"{v:g}" for v in d6.noise_std])
    axs[0].set_ylim(0, 118)
    axs[0].set_xlabel("Trajectory observation noise $\\sigma_{\\rm obs}$")
    axs[0].set_ylabel("Recovery rate (%)")
    ax0r = axs[0].twinx()
    ax0r.spines["top"].set_visible(False)
    ax0r.plot(x, d6.err, "o--", color="#d62728", lw=1.8, ms=6, label="Rollout $L_2$ error (right)")
    ax0r.set_ylabel("Rollout $L_2$ error", color="#d62728")
    ax0r.tick_params(axis="y", colors="#d62728")
    ax0r.set_ylim(-0.05, 1.25)
    axs[0].set_title("(a) PySINDy ODE discovery & noise cliff (6 traj.)")
    lines1, labs1 = axs[0].get_legend_handles_labels()
    lines2, labs2 = ax0r.get_legend_handles_labels()
    axs[0].legend(lines1 + lines2, labs1 + labs2, loc="center left", bbox_to_anchor=(0.01, 0.56),
                  fontsize=6.7, frameon=True, framealpha=0.94)

    # (b) Closed-loop post-bifurcation replacement on Duffing ODE
    g005 = loop[np.isclose(loop.obs_noise, 0.005)].groupby("kappa").mean(numeric_only=True)
    g020 = loop[np.isclose(loop.obs_noise, 0.020)].groupby("kappa").mean(numeric_only=True)
    axs[1].plot(g005.index, g005.phase3_sindy_replacement, "o-", color="#d62728", lw=2.0, ms=5,
                label="Phase 3: PySINDy replacement ($\\sigma=0.005$, mean +0.483)")
    axs[1].plot(g020.index, g020.phase3_sindy_replacement, "s-.", color="#ff7f0e", lw=1.6, ms=4.5,
                label="Phase 3: PySINDy replacement ($\\sigma=0.020$, mean +0.357)")
    axs[1].plot(g005.index, g005.fixed_expert_oracle, "k--", lw=1.5,
                label="Fixed-expert Oracle (mean +0.116)")
    axs[1].plot(g005.index, g005.phase2_audited_fallback, "^:", color="#9467bd", lw=1.5, ms=4.5,
                label="Phase 2: Audited fallback (mean +0.111)")
    axs[1].plot(g005.index, g005.alwayson, "v:", color="#8c564b", lw=1.3, ms=4,
                label="Stale ReLU expert (mean -0.080)")
    axs[1].axvline(0.0, color="#333333", ls=":", lw=0.9)
    axs[1].axhline(0.0, color="#555555", lw=0.7)
    axs[1].set_xlabel("Bifurcation stiffness $\\kappa$ (single-well $<0 \\to$ double-well $>0$)")
    axs[1].set_ylabel("Net advantage $\\Delta_{\\rm net}$ over generalist")
    axs[1].set_title("(b) Closed-loop Duffing ODE: 4.2x above fixed-expert Oracle")
    axs[1].legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.92)

    # (c) Z3 Formal Verification Timing & Status (8/8 PASS)
    ids = [r["id"] for r in z3_d]
    ts = [max(r["time_s"] * 1000.0, 0.2) for r in z3_d]  # ms
    cols = ["#ff7f0e" if r["result"] == "sat" else "#2ca02c" for r in z3_d]
    short_desc = [
        "Z3-1: Refute Thm 3(iii) [SAT]",
        "Z3-2: Prove Thm 3' 5-link [UNSAT]",
        "Z3-3a: Cert. Accept iff [UNSAT]",
        "Z3-3b: Cert. Reject iff [UNSAT]",
        "Z3-4: 3-Way <= 2-Way [UNSAT]",
        "Z3-5: Thm 7 Collapse [UNSAT]",
        "Z3-6: Thm 8 Ville Drift [UNSAT]",
        "Z3-7: Thm 9 Packing QE [UNSAT]",
    ]
    y_pos = np.arange(len(ids))[::-1]
    axs[2].barh(y_pos, ts, color=cols, alpha=0.88)
    for yp, ms_v in zip(y_pos, ts):
        axs[2].text(ms_v + 1.5, yp, f"{ms_v:.1f} ms", va="center", fontsize=7.2)
    axs[2].set_yticks(y_pos); axs[2].set_yticklabels(short_desc, fontsize=7.5)
    axs[2].set_xlim(0, max(ts) * 1.32)
    axs[2].set_xlabel("Z3 SMT solver time (ms)")
    axs[2].set_title("(c) Z3 formal proofs: 8/8 PASS (orange=CE, green=proof)", fontsize=9.2)

    fig.suptitle("Phase 3 (Tools: PySINDy & Z3) — Post-Bifurcation ODE Discovery and Machine-Checked Formal Proofs",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig9_phase3_z3_and_pysindy.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 10: Symbolic Scaling-Law Discovery (PhySO vs SymRegg vs pykan) & OOD Scaling
# ---------------------------------------------------------------------------
def make_fig10():
    ood = pd.read_csv(os.path.join(RES, "cross_verify_ood.csv"))
    sf = json.load(open(os.path.join(RES, "scaling_formulas.json")))
    sr_fair = json.load(open(os.path.join(RES, "symregg_fair.json")))
    df2 = pd.read_csv(os.path.join(RES, "scaling_dataset_f2_ville.csv"))
    df3 = pd.read_csv(os.path.join(RES, "scaling_dataset_f3_collapse.csv"))

    fig, axs = plt.subplots(1, 3, figsize=(14.8, 4.1), constrained_layout=True)

    # (a) F1-CritRadius OOD Physical Unit-Rescaling Test (k = 0.05..20x)
    styles = [
        ("Exact-Analytic(Thm6+9)", "k--", "#111111", "Exact analytic (Thm 6+9)"),
        ("PhySO", "o-", "#2ca02c", "PhySO (units enforced — 100% invariant)"),
        ("SymRegg", "s-.", "#1f77b4", "SymRegg 150g (unit-free — fails $k<1$)"),
        ("SymRegg(gen=2000)", "D:", "#9467bd", "SymRegg 2000g (unit-free — $R^2=-62$)"),
        ("pykan", "^:", "#d62728", "pykan (dense exp/poly — $R^2=-37k$)"),
    ]
    for tool, mk, col, lab in styles:
        sub = ood[ood.tool == tool].sort_values("scale_k")
        if len(sub) == 0:
            continue
        r2_plot = np.clip(sub.r2_ood.values, -1.2, 1.05)
        axs[0].plot(sub.scale_k, r2_plot, mk, color=col, lw=1.75, ms=5.2, label=lab)
    axs[0].axvline(1.0, color="#333333", ls=":", lw=0.9)
    axs[0].axhline(0.0, color="#555555", lw=0.7)
    axs[0].set_xscale("log")
    axs[0].set_xticks([0.05, 0.2, 1.0, 5.0, 20.0])
    axs[0].set_xticklabels(["0.05x", "0.2x", "1x\n(train)", "5x", "20x"])
    axs[0].set_ylim(-1.32, 1.12)
    axs[0].set_xlabel("Output-error unit rescaling factor $k$ ($L_y, \\Delta_s \\mapsto k L_y, k \\Delta_s$)")
    axs[0].set_ylabel("OOD $R^2$ (clipped at $-1.2$)")
    axs[0].set_title("(a) F1-CritRadius: Dimensional invariance stress test")
    axs[0].legend(loc="lower center", fontsize=6.4, frameon=True, framealpha=0.93)

    # (b) F2-VilleStop Held-Out Test Predictions (PhySO vs SymRegg 150g & 2000g)
    rng_sp = np.random.default_rng(7)
    perm2 = rng_sp.permutation(len(df2)); n2_tr = int(0.70 * len(df2))
    X2_te = df2[["gamma", "sig", "Ldel"]].values[perm2[n2_tr:]]
    y2_te = df2["E_tau"].values[perm2[n2_tr:]]
    axs[1].plot([0, y2_te.max() * 1.05], [0, y2_te.max() * 1.05], "k--", lw=1.0, label="Exact $y=\\hat y$")
    for item in sf:
        if item["task"] == "F2-VilleStop" and item["tool"] == "PhySO":
            yp = _eval_sym(item["formula"], ["gam", "sig", "Ldel"], X2_te, protected_log=True)
            axs[1].scatter(y2_te, yp, color="#2ca02c", marker="o", s=28, alpha=0.85,
                           label=f"PhySO ($R^2_{{\\rm te}}={item['r2_test']:.3f}$)")
    for item in sr_fair:
        if item["task"] == "F2-VilleStop":
            b = item["best"]
            yp = _eval_sym(b["formula"], ["gamma", "sig", "Ldel"], X2_te, protected_log=False)
            axs[1].scatter(y2_te, yp, color="#9467bd", marker="D", s=24, alpha=0.82,
                           label=f"SymRegg 2000g ($R^2_{{\\rm te}}={b['r2_test']:.3f}$)")
    for item in sf:
        if item["task"] == "F2-VilleStop" and item["tool"] == "SymRegg":
            yp = _eval_sym(item["formula"], ["gam", "sig", "Ldel"], X2_te, protected_log=False)
            axs[1].scatter(y2_te, yp, color="#1f77b4", marker="s", s=20, alpha=0.55,
                           label=f"SymRegg 150g ($R^2_{{\\rm te}}={item['r2_test']:.3f}$)")
    axs[1].set_xlabel("True Monte Carlo $\\mathbb{E}[\\tau]$ (held-out test)")
    axs[1].set_ylabel("Symbolic formula prediction $\\hat\\tau$")
    axs[1].set_title("(b) F2-VilleStop: Held-out stopping-time law (Thm. 8)")
    axs[1].legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    # (c) F3-Collapse Held-Out Test Predictions (PhySO vs SymRegg 150g & 2000g)
    perm3 = rng_sp.permutation(len(df3)); n3_tr = int(0.70 * len(df3))
    X3_te = df3[["m", "r", "sigma"]].values[perm3[n3_tr:]]
    y3_te = df3["collapse"].values[perm3[n3_tr:]]
    axs[2].plot([0, 1.05], [0, 1.05], "k--", lw=1.0, label="Exact $y=\\hat y$")
    for item in sf:
        if item["task"] == "F3-Collapse":
            col = "#2ca02c" if item["tool"] == "PhySO" else "#1f77b4"
            mk = "o" if item["tool"] == "PhySO" else "s"
            lab_nm = "PhySO" if item["tool"] == "PhySO" else "SymRegg 150g"
            yp = _eval_sym(item["formula"], ["m", "r", "sigma"], X3_te, protected_log=(item["tool"] == "PhySO"))
            axs[2].scatter(y3_te, yp, color=col, marker=mk, s=26, alpha=0.82,
                           label=f"{lab_nm} ($R^2_{{\\rm te}}={item['r2_test']:.3f}$)")
    for item in sr_fair:
        if item["task"] == "F3-Collapse":
            b = item["best"]
            yp = _eval_sym(b["formula"], ["m", "r", "sigma"], X3_te, protected_log=False)
            axs[2].scatter(y3_te, yp, color="#9467bd", marker="D", s=22, alpha=0.72,
                           label=f"SymRegg 2000g ($R^2_{{\\rm te}}={b['r2_test']:.3f}$)")
    axs[2].set_xlabel("Empirical collapse $\\mathcal{W}_{c^{\\rm loc}}/W_{\\rm sec}$ (held-out test)")
    axs[2].set_ylabel("Symbolic formula prediction")
    axs[2].set_title("(c) F3-Collapse: Tangent-plane collapse law (Thm. 7)")
    axs[2].legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 3 (Tools: PhySO, SymRegg, pykan, Z3) — Symbolic Scaling-Law Discovery & Dimensional Invariance",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig10_phase3_symbolic_scaling.png"))
    plt.close(fig)


# ---------------------------------------------------------------------------
# Fig 11: PyKAN Extrapolation & Symbolic Snapping Brittleness Diagnosis
# ---------------------------------------------------------------------------
def make_fig11():
    ext = pd.read_csv(os.path.join(RES, "pykan_extrapolation.csv"))
    abl = pd.read_csv(os.path.join(RES, "pykan_ablation.csv"))

    fig, axs = plt.subplots(1, 2, figsize=(12.2, 4.1), constrained_layout=True)

    # (a) E4 1-D Extrapolation OOD RMSE (log scale!) across noise={0, 0.05, 0.15}
    noises = [0.0, 0.05, 0.15]
    x = np.arange(len(noises))
    w = 0.16
    series = [
        ("ReLU-MLP", [ext[(ext.task == "K1a-E4-1D") & np.isclose(ext.noise, s) & (ext.model == "ReLU-MLP")].rmse_ood.iloc[0] for s in noises], "#1f77b4"),
        ("Spline-KAN", [ext[(ext.task == "K1a-E4-1D") & np.isclose(ext.noise, s) & (ext.model == "Spline-KAN")].rmse_ood.iloc[0] for s in noises], "#ff7f0e"),
        ("SymKAN Default (w=0.8)", [abl[np.isclose(abl.noise, s) & (abl["mode"] == "SymKAN-Default(w=0.8)")].rmse_ood.iloc[0] for s in noises], "#d62728"),
        ("SymKAN FitOnly (w=0.0)", [abl[np.isclose(abl.noise, s) & (abl["mode"] == "SymKAN-FitOnly(w=0.0)")].rmse_ood.iloc[0] for s in noises], "#9467bd"),
        ("SymKAN Guided (a=[0,5])", [abl[np.isclose(abl.noise, s) & (abl["mode"] == "SymKAN-GuidedRange(w=0.0,a=[0,5])")].rmse_ood.iloc[0] for s in noises], "#2ca02c"),
    ]
    for i, (lab, vals, col) in enumerate(series):
        bars = axs[0].bar(x + (i - 2) * w, vals, width=w, color=col, label=lab, alpha=0.9)
        for b, v in zip(bars, vals):
            if v < 0.02:
                axs[0].text(b.get_x() + b.get_width() / 2, v * 1.6, f"{v:.1e}" if v < 1e-3 else f"{v:.4f}",
                            ha="center", va="bottom", fontsize=6.2, rotation=90, color="#1a6e1a", fontweight="bold")
    axs[0].set_yscale("log")
    axs[0].set_ylim(1e-7, 15.0)
    axs[0].set_xticks(x); axs[0].set_xticklabels([f"$\\sigma={s}$" for s in noises])
    axs[0].set_xlabel("Training label noise $\\sigma$")
    axs[0].set_ylabel("OOD Extrapolation RMSE on $[1, 2.5]$ (log scale)")
    axs[0].set_title("(a) E4 $y=\\sin(3x)$: Guided SymKAN beats ReLU by $10^6\\times$,\nbut default auto_symbolic fails!")
    axs[0].legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92)

    # (b) K1b N1 4-D Target: In-distribution vs OOD RMSE
    k1b = ext[ext.task == "K1b-N1-4D"]
    mods = ["ReLU-MLP", "Additive-KAN([4,4,1])-Spline", "MultKAN([4,[2,1],1])-Spline",
            "Additive-KAN([4,4,1])-Symbolic", "MultKAN([4,[2,1],1])-Symbolic"]
    mlabs = ["ReLU\nMLP", "Add-KAN\n(Spline)", "MultKAN\n(Spline)", "Add-KAN\n(AutoSym)", "MultKAN\n(AutoSym)"]
    x2 = np.arange(len(mods))
    w2 = 0.34
    in_vals = [k1b[k1b.model == m].rmse_in.iloc[0] for m in mods]
    ood_vals = [k1b[k1b.model == m].rmse_ood.iloc[0] for m in mods]
    axs[1].bar(x2 - w2 / 2, in_vals, width=w2, color="#1f77b4", label="In-distribution RMSE")
    axs[1].bar(x2 + w2 / 2, ood_vals, width=w2, color="#ff7f0e", label="OOD Extrapolation RMSE (1.7x scale)")
    axs[1].set_xticks(x2); axs[1].set_xticklabels(mlabs, fontsize=7.8)
    axs[1].set_ylabel("RMSE (lower is better)")
    axs[1].set_title("(b) N1 4-D target $\\psi(u)$: Spline-KAN beats ReLU,\nbut unsupervised 4-D auto_symbolic degrades both")
    axs[1].legend(loc="upper left", fontsize=7.5, frameon=True, framealpha=0.92)

    fig.suptitle("Phase 3 (Tool: pykan) — Kolmogorov-Arnold Networks: Extrapolation Power vs. Auto-Symbolic Brittleness",
                 fontsize=11, fontweight="bold")
    fig.savefig(os.path.join(FIG, "fig11_phase3_pykan_extrapolation.png"))
    plt.close(fig)


if __name__ == "__main__":
    make_fig9()
    make_fig10()
    make_fig11()
    print("Generated fig9..fig11 cleanly in", FIG)
