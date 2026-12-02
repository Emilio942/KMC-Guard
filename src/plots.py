"""Figures for the synthetic study -> figures/"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "results", "synthetic", "tables")
F = os.path.join(ROOT, "figures"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 140, "savefig.bbox": "tight"})
C = {"Euclid": "tab:blue", "Sens-sec": "tab:orange", "Sens-loc": "tab:red", "Hybrid": "tab:green",
     "LLC-Hybrid": "tab:purple", "RandomCheck": "tab:gray", "Oracle": "black", "AlwaysOn": "tab:brown",
     "AlwaysOff": "tab:pink", "TriggerOnly": "tab:olive", "LLC-only": "tab:cyan"}


def rd(name): return pd.read_csv(os.path.join(T, name))


# ----------------------------------------------------------------------------- Fig 1: metrics (Q2)
def fig1():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    # (a) W1 and W1c vs rho for E1/E2/E3(theta=0,90)
    for scen, ls, lab in [("E1-aligned-nullspace", "-", "E1 aligned nullspace"),
                          ("E2-misaligned-nullspace", "--", "E2 misaligned (kappa=1)")]:
        i = rd(f"info_{scen}.csv")
        if scen.startswith("E2"): i = i[np.isclose(i.kappa, 1.0)]
        g = i.groupby("rho")[["w1", "w1c_sec"]].mean()
        axs[0].plot(g.index, g.w1, color="tab:blue", ls=ls, label=f"$W_1$ {lab}")
        axs[0].plot(g.index, g.w1c_sec, color="tab:orange", ls=ls, label=f"$W_{{1,c}}$ {lab}")
    i = rd("info_E3-mixed-drift.csv")
    for th, col in [(0, "tab:green"), (90, "tab:red")]:
        g = i[i.theta_deg == th].groupby("rho")[["w1", "w1c_sec"]].mean()
        axs[0].plot(g.index, g.w1, color=col, ls=":", label=f"$W_1$ E3 $\\theta$={th}°")
        axs[0].plot(g.index, g.w1c_sec, color=col, ls="-.", label=f"$W_{{1,c}}$ E3 $\\theta$={th}°")
    axs[0].set(xlabel="shift $\\rho$", ylabel="distance to $\\mu_{ref}$", title="(a) Euclid $W_1$ vs sensitivity $W_{1,c}$ (secant)")
    axs[0].legend(fontsize=6, ncol=2); axs[0].set_ylim(0, 10)
    # (b) error change vs rho
    for scen, ls, lab in [("E1-aligned-nullspace", "-", "E1 aligned"), ("E2-misaligned-nullspace", "--", "E2 misaligned $\\kappa$=1"),
                          ("E2-misaligned-nullspace", "-.", "E2 misaligned $\\kappa$=2")]:
        i = rd(f"info_{scen}.csv")
        if scen.startswith("E2"):
            k = 1.0 if "1" in lab else 2.0; i = i[np.isclose(i.kappa, k)]
        g = i.groupby("rho").de.mean()
        axs[1].plot(g.index, g.values, ls=ls, label=lab)
    i = rd("info_E3-mixed-drift.csv")
    for th, col in [(0, "tab:green"), (30, "tab:olive"), (60, "tab:brown"), (90, "tab:red")]:
        g = i[i.theta_deg == th].groupby("rho").de.mean(); axs[1].plot(g.index, g.values, color=col, label=f"E3 $\\theta$={th}°")
    axs[1].axhline(0.2, color="k", lw=0.8, ls="--", label="$\\varepsilon=0.2$"); axs[1].set_ylim(-0.1, 3)
    axs[1].set(xlabel="shift $\\rho$", ylabel="$\\mathbb{E}_\\mu[e]-\\bar e_{ref}$", title="(b) true error change $\\mathbb{E}_\\mu[e]-\\bar e_{ref}$")
    axs[1].legend(fontsize=7)
    # (c) net Delta vs rho, E3 theta=0 and 90, global thresholds
    st = rd("stream_E3-mixed-drift.csv")
    for th, mk in [(0, "-"), (90, "--")]:
        a = st[st.theta_deg == th]
        for pol in ["Euclid", "Sens-sec", "Oracle"]:
            piv = a[a.policy == pol].pivot_table(index="rho", values="net").iloc[::1]
            axs[2].plot(piv.index, piv.net.values, mk, color=C[pol], label=f"{pol} $\\theta$={th}°")
    axs[2].axhline(0, color="k", lw=0.6)
    axs[2].set(xlabel="shift $\\rho$", ylabel="net $\\Delta$ (check cost 0.05)", title="(c) E3 mixed drift, one global threshold per policy")
    axs[2].legend(fontsize=6, ncol=2)
    fig.suptitle("Q2 — what the sensitivity-weighted ground metric sees and closes", y=1.04)
    fig.savefig(os.path.join(F, "fig1_metrics_q2.png"))


# ----------------------------------------------------------------------------- Fig 2: triggers (Q1)
def fig2():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    # (a) net Delta vs rho for E5
    st = rd("stream_E5-offset.csv")
    for pol in ["Euclid", "Hybrid", "LLC-Hybrid", "RandomCheck", "Oracle"]:
        piv = st[st.policy == pol].groupby("rho").net.mean()
        axs[0].plot(piv.index, piv.values, color=C[pol], label=pol)
    axs[0].set(xlabel="mass on offset region $w$", ylabel="net $\\Delta$", title="(a) E5 offset switch (one global threshold each)")
    axs[0].legend(fontsize=7)
    # (b) Pareto: check rate vs Delta (E5 and E7)
    for scen, ls in [("E5-offset", "-"), ("E7-kink", "--")]:
        for pol in ["Hybrid", "LLC-Hybrid", "RandomCheck"]:
            p = rd(f"pareto_{scen}_{pol}.csv")
            axs[1].plot(p.check_rate, p.delta, ls=ls, color=C[pol], label=f"{pol} {scen[:2]}")
    axs[1].set(xlabel="check rate (fraction of samples labelled)", ylabel="gross $\\Delta$ (Pareto front over thresholds)",
               title="(b) trigger efficiency: $\\Delta$ vs check budget")
    axs[1].legend(fontsize=6)
    # (c) AUC of Khat vs LLC on escape samples
    rows = []
    for scen in ["E4-extrapolation", "E5-offset", "E7-kink"]:
        i = rd(f"info_{scen}.csv")
        for _, r in i.iterrows():
            rows.append(dict(scen=scen, rho=r.rho, auc_K=r.auc_Khat_escape, auc_L=r.auc_LLC_escape, frac_esc=r.frac_escape))
    a = pd.DataFrame(rows)
    for scen, mk in [("E4-extrapolation", "o"), ("E5-offset", "s")]:
        g = a[a.scen == scen].groupby("rho")[["auc_K", "auc_L"]].mean()
        axs[2].plot(g.index, g.auc_K, mk + "-", color="tab:green", label="AUC $\\hat K$ (" + scen[:2] + ")")
        axs[2].plot(g.index, g.auc_L, mk + "--", color="tab:purple", label="AUC LLC (" + scen[:2] + ")")
    axs[2].axhline(0.5, color="k", lw=0.6, ls=":")
    axs[2].set(xlabel="drift magnitude $\\rho$", ylabel="AUC for overturn set (escape samples only)", ylim=(0, 1.05),
               title="(c) AUC for overturn set, escape samples only")
    axs[2].legend(fontsize=7)
    fig.suptitle("Q1 — residual-check triggers: gradient proxy vs path certificate (LLC)", y=1.04)
    fig.savefig(os.path.join(F, "fig2_triggers_q1.png"))


# ----------------------------------------------------------------------------- Fig 3: K* curves + bifurcation
def fig3():
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4))
    for scen, col in [("E4-extrapolation", "tab:blue"), ("E5-offset", "tab:orange"), ("E7-kink", "tab:green")]:
        kc = rd(f"kcurve_{scen}.csv"); info = rd(f"info_{scen}.csv")
        m = kc.groupby("K").agg(net=("net", "mean"), oracle=("oracle", "mean"), euclid=("euclid_best", "mean")).reset_index()
        m = m[m.K > 0]
        axs[0].plot(m.K, m.net, color=col, label=f"Hybrid net $\\Delta$ ({scen[:2]})")
        axs[0].axhline(m.euclid.iloc[0], color=col, ls=":", lw=0.8)
        axs[0].axhline(m.oracle.iloc[0], color=col, ls="--", lw=0.8)
        Kth = info.Khat_ref_max.mean()
        axs[0].axvline(Kth, color=col, lw=0.8, alpha=0.6)
    axs[0].set(xscale="log", xlabel="trigger level $K^\\star$  ($\\hat K(x)=\\|\\nabla f(x)\\|$)", ylabel="net $\\Delta$",
               title="(a) Hybrid vs $K^\\star$ (dotted: Euclid, dashed: Oracle, vline: $K^\\star_{th}$)")
    axs[0].legend(fontsize=7)
    # (b) E6 bifurcation
    st = rd("stream_E6-pitchfork.csv"); i = rd("info_E6-pitchfork.csv")
    for pol in ["Euclid", "Sens-sec", "Hybrid", "LLC-Hybrid", "Oracle"]:
        piv = st[st.policy == pol].groupby("kappa").net.mean(); axs[1].plot(piv.index, piv.values, color=C[pol], label=pol)
    g = i.groupby("kappa").e_mean.mean()
    ax2 = axs[1].twinx(); ax2.plot(g.index, g.values, color="tab:red", ls="--", lw=0.9, label="$\\mathbb{E}[e]$ (expert)")
    ax2.set_ylabel("$\\mathbb{E}_\\mu[e]$", color="tab:red"); ax2.tick_params(axis="y", colors="tab:red")
    axs[1].axvline(0, color="k", lw=0.6, ls=":"); axs[1].set(xlabel="bifurcation parameter $\\kappa$", ylabel="net $\\Delta$",
                                                                title="(b) E6 pitchfork (target-side switch, $W_1$ const in $\\kappa$)")
    axs[1].legend(fontsize=7, loc="center right")
    # (c) net vs rho E4
    st = rd("stream_E4-extrapolation.csv")
    for pol in ["Euclid", "Hybrid", "LLC-Hybrid", "RandomCheck", "Oracle"]:
        piv = st[st.policy == pol].groupby("rho").agg(net=("net", "mean"), cr=("check_rate", "mean"))
        axs[2].plot(piv.index, piv.net, color=C[pol], label=pol)
    axs[2].set(xlabel="escape mass $\\rho$ (stream $U[-1,1+\\rho]$)", ylabel="net $\\Delta$", title="(c) E4 ReLU extrapolation (flat gradient)")
    axs[2].legend(fontsize=7)
    fig.suptitle("Q1 — the sharp threshold $K^\\star$ and the pitchfork bifurcation", y=1.04)
    fig.savefig(os.path.join(F, "fig3_kstar_bifurcation.png"))


if __name__ == "__main__":
    fig1(); fig2(); fig3()
    print("figures written to", F)
