"""Neural (N1) summary tables + figure."""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.analyze import best_global, stream_table

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "neural"); F = os.path.join(ROOT, "figures"); os.makedirs(F, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "figure.dpi": 140, "savefig.bbox": "tight"})
C = {"Euclid": "tab:blue", "Sens-sec": "tab:orange", "Sens-loc": "tab:red", "Hybrid": "tab:green",
     "LLC-Hybrid": "tab:purple", "RandomCheck": "tab:gray", "Oracle": "black", "AlwaysOn": "tab:brown"}
ORDER = ["AlwaysOff", "Euclid", "Sens-sec", "Sens-loc", "Hybrid", "TriggerOnly", "LLC-Hybrid", "LLC-only", "RandomCheck", "Oracle", "AlwaysOn"]

def main():
    df = pd.read_csv(os.path.join(OUT, "raw_neural.csv")); info = pd.read_csv(os.path.join(OUT, "info_neural.csv"))
    if "theta_deg" in df.columns and df.theta_deg.isna().all(): df = df.drop(columns="theta_deg")
    summ = []
    tabs = os.path.join(OUT, "tables"); os.makedirs(tabs, exist_ok=True)
    fig, axs = plt.subplots(1, 4, figsize=(15, 3.2))
    for k, (scen, ax) in enumerate(zip(sorted(df.scenario.unique()), axs)):
        d = df[df.scenario == scen]; i = info[info.scenario == scen]
        out, best = best_global(d, 0.05, group_cols=("scenario",)); st = stream_table(out)
        st.to_csv(os.path.join(tabs, f"stream_{scen}.csv"), index=False); i.to_csv(os.path.join(tabs, f"info_{scen}.csv"), index=False)
        sm = out.groupby("policy").agg(net=("net", "mean"), gap=("gap", "mean"), check_rate=("check_rate", "mean"),
                                       fn_mass=("fn_mass", "mean"), fp_mass=("fp_mass", "mean")).reset_index()
        base, orc = sm.loc[sm.policy == "Euclid", "net"].iloc[0], sm.loc[sm.policy == "Oracle", "net"].iloc[0]
        for _, r in sm.iterrows():
            summ.append(dict(scenario=scen, policy=r.policy, net=r.net, gap=r.gap, check_rate=r.check_rate,
                             fn_mass=r.fn_mass, fp_mass=r.fp_mass,
                             gap_closure_vs_euclid=(r.net - base) / (orc - base) if (orc - base) > 1e-9 else np.nan))
        # figure: distances + net
        g = i.groupby("rho")[["w1", "w1c_sec", "w1c_loc"]].mean()
        ax.plot(g.index, g.w1, color="tab:blue", label="$W_1$ (Euclid)")
        ax.plot(g.index, g.w1c_sec, color="tab:orange", label="$W_{1,c}$ secant (=pushforward)")
        ax.plot(g.index, g.w1c_loc, color="tab:red", ls="--", label="$W_{1,c}$ local $\\|J(x)(x-x')\\|$")
        ax.set_xlabel("$\\rho$" + (" (=bifurcation param. $\\kappa$)" if "pitchfork" in scen else ""))
        ax.set_ylabel("distance"); ax.set_yscale("log"); ax.set_title(scen)
        ax2 = ax.twinx()
        for pol in ["Euclid", "Sens-sec", "LLC-Hybrid", "Oracle"]:
            p = st[st.policy == pol].groupby("rho").net.mean(); ax2.plot(p.index, p.values, color=C[pol], ls=":", lw=1.1)
        ax2.axhline(0, color="k", lw=0.5); ax2.set_ylabel("net $\\Delta$ (dotted)")
        if k == 0: ax.legend(fontsize=6, loc="upper left")
    fig.suptitle("N1 — learned ReLU expert (d=16): distances (solid, log) and gated net-$\\Delta$ (dotted; Euclid blue, Sens orange, LLC purple, Oracle black)", y=1.04)
    fig.savefig(os.path.join(F, "fig4_neural.png"))
    S = pd.DataFrame(summ); S["policy"] = pd.Categorical(S.policy, ORDER, ordered=True); S = S.sort_values(["scenario", "policy"])
    S.to_csv(os.path.join(tabs, "summary_neural.csv"), index=False)
    with open(os.path.join(tabs, "summary_neural.md"), "w") as f:
        for scen, g in S.groupby("scenario", sort=False):
            f.write(f"\n### {scen}\n\n" + g.drop(columns="scenario").to_markdown(index=False, floatfmt=".3f") + "\n")
    print(S.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

if __name__ == "__main__":
    main()
